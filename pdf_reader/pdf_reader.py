"""PDFから本文・表・グラフを読み取り、出典と一緒に保存する。

【全体の流れ】
    PDFとページ指定（例　1-3,5）
      ↓ 読み取るページを決め、今回の保存先を作る
    1ページずつ文字・罫線・図形の位置を記録
      ↓ 埋め込み画像は images.py で文字を認識（OCR）
    本文・表・グラフの候補
      ↓ ページをまたいで繰り返す章名などを本文から分ける
    画面で確認するデータ、本文のテキスト、表とグラフのCSV
      ↓ chunks.py の save_chunks に渡す
    方式A・B・Cで分けた抜粋と、元のページに戻るための出典

【このコードで使う用語】
    record      1ページ分の読み取り結果。本文、図表、出典、注意点が入る。
    bbox        紙面上の範囲を示す [左, 上, 右, 下]。左上を原点とする。
    OCR         写真やスキャン画像に写った文字を読み取る処理。
    pdf_page    表紙を1と数えたPDFの通し番号。
    printed_page  紙面に印刷されたページ番号。例として白書のPDF 15ページは紙面2ページ。

【読み始める場所】
    まず第2章の extract_pdf を読む。具体的な処理は第3章から順にたどれる。
    操作画面からは app.py が、コマンドからは最後の main が同じ関数を呼ぶ。

【実行例】
    Windowsでは start.cmd を開く。必要なライブラリは app.py の PACKAGES に記載。
    コマンドで実行する例　python pdf_reader.py document.pdf --pages 15,230,309
"""
from __future__ import annotations

import argparse
import sys
import hashlib
import csv
import json
import re
import statistics
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pdfplumber
from pypdf import PdfReader

from chunks import save_chunks
from images import (
    analyze, extract_bar_charts, extract_image_tables, join_words,
    local_vision_models, native_charts, ocr_session, ocr_status, prepare_ocr_image,
    raster_bar_rectangles, read_image, render_page,
)


# ============================================================
# 1. 基本設定と読み取り条件
# ============================================================


SCHEMA_VERSION = "2.5"
OCR_RENDER_SCALE = 2.7  # 細かい文字を読むため、PDFを拡大して画像化。
# 同じ側の余白に3ページ以上現れる文字列を、繰り返しの候補にする。
MIN_MARGIN_PAGES = 3
# 表の外枠が少しずれていても同じ表として扱う。四辺のずれの合計で比較する。
TABLE_EDGE_TOLERANCE = 25

WARNING_LABELS = {
    "needs_ocr": "PDFから文字を直接取得できませんでした。原文と画像の文字を確認してください。",
    "figure_review": "図・画像があります。数値と項目の対応は原文で確認してください。",
    "table_review": "表の候補があります。セル・見出し・注記は未検証です。",
    "layout_review": "横並びの文字領域があります。読み順を確認してください。",
    "replacement_characters": "置換文字または未解決の文字コードが含まれています。",
    "margin_profile": "白書用の余白ルールを適用しました。分離した文字も保存しています。",
    "table_error": "表の検出で問題が発生しました。本文の抽出結果は保存しています。",
    "page_error": "ページの読み取りに失敗しました。エラー内容を確認してください。",
    "ocr_unavailable": "日本語OCRが利用できません。Windowsの日本語言語機能を確認してください。",
    "ocr_failed": "画像の文字認識で問題が発生しました。取得済みの本文は保存しています。",
    "ocr_review": "画像から文字を認識しました。数字・固有名詞・読み順は原文と照合してください。",
    "chart_review": "グラフの項目と印字値を抽出しました。未読の値は空欄です。原文で確認してください。",
    "chart_estimate": "「概算」と表示した値は、目盛りと図形から求めています。引用前に元の統計を確認してください。",
    "chart_unresolved": "図の見出しがありますが、数値を取り出せませんでした。原文や画像AIの結果を確認してください。",
    "vision_review": "ローカル画像AIの読み取り結果です。誤読や推測が含まれ得るため、別欄に保存しています。",
    "vision_failed": "ローカル画像AIの処理に失敗しました。本文・OCRなどの結果は保存しています。",
    "enrichment_error": "画像・グラフ処理の一部で問題が発生しました。エラー内容を確認してください。",
}


class ExtractionCancelled(Exception):
    """利用者が中止した場合に、処理の失敗と区別して画面に伝える。"""


@dataclass(frozen=True)
class ReadOptions:
    """画面とコマンドのどちらからでも指定できる、全ページ共通の設定。"""

    profile: str
    tables: bool
    charts: bool
    vision_model: str | None


@dataclass(frozen=True)
class Document:
    """全ページから参照する原本の情報。内部のページ番号は0から数える。"""

    source: Path
    document_id: str
    total_pages: int
    selected: list[int]
    labels: list[str]


# ============================================================
# 2. PDFを1冊読み取る流れ
# ============================================================


def extract_pdf(
    source: str | Path,
    output_root: str | Path,
    pages: str = "all",
    profile: str = "standard",
    tables: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    charts: bool = True,
    vision_model: str | None = None,
) -> tuple[Path, dict]:
    """指定したPDFを読み取り、保存先フォルダーと処理結果の辞書を返します。

    設定確認 → ページごとの文字・図表抽出 → 余白整理 → JSON・CSV保存。
    progressは進捗通知、cancelledは中止要求の確認に使う関数です。
    毎回新しいフォルダーを作り、原本や以前の結果を上書きしません。"""

    # 1. 原本と設定を確認する。ここで失敗した場合は出力フォルダーを作らない。
    source = Path(source).expanduser().resolve()
    options = ReadOptions(profile, tables, charts, vision_model)
    validate_input(source, options)
    started = time.perf_counter()
    document = open_document(source, pages)
    ocr_config = ocr_status()

    # 2. 読み取りごとに新しい保存先を作る。中止した場合も前回の結果は残る。
    run = create_output_folder(source, Path(output_root).expanduser().resolve())
    status_file = run / "status.json"
    write_json(status_file, {"status": "running", "document_id": document.document_id})
    records = []
    try:
        # 3. 本文と図表をページごとに読み、途中経過を保存する。
        read_pages(document, options, run, ocr_config, records, progress, cancelled)

        # 4. 全ページがそろってから、繰り返す章名や余白を判定する。
        organize_text(records, profile)

        # 5. 読み取り結果と、確認が必要なページの一覧を保存する。
        # ページ全体の記録と、検索するための短い抜粋は別々に保存する。
        chunk_counts = save_chunks(run, records)
        save_results(run, records)
        summary = build_summary(document, records, options, ocr_config, started)
        summary["chunk_counts"] = chunk_counts
        write_json(run / "summary.json", summary)
        status = "completed_with_errors" if summary["pages_with_processing_errors"] else "completed"
        write_json(status_file, {"status": status, "processed_pages": len(records)})
        return run, summary
    except BaseException as exc:
        write_json(
            status_file,
            {
                "status": (
                    "cancelled" if isinstance(exc, ExtractionCancelled) else "failed"
                ),
                "processed_pages": len(records),
                "error": str(exc),
            },
        )
        raise


# ============================================================
# 3. 原本の確認と保存先の準備
# ============================================================


def validate_input(source: Path, options: ReadOptions) -> None:
    """読み取りを始める前に、ファイルや選択した機能が使えるか調べる。"""
    if not source.is_file():
        raise ValueError(f"PDFが見つかりません: {source}")
    if options.profile not in ("standard", "whitepaper"):
        raise ValueError("未知の余白設定です。")
    if options.vision_model and options.vision_model not in local_vision_models()["models"]:
        raise ValueError(
            "画像対応のローカルOllamaモデルがありません。画像AIなしで実行できます。"
        )


def parse_pages(value: str, total: int) -> list[int]:
    """ページ指定（例：1-3,5）を、重複のない番号一覧に変えます。
    返り値は内部処理用の0始まりです。不正な範囲はエラーにします。"""
    value = value.strip()
    if not value or value.lower() == "all":
        return list(range(total))
    result = set()
    for part in value.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not match:
            raise ValueError(
                "ページは 1-10,95-97 の形式、または all で指定してください。"
            )
        start, end = int(match[1]), int(match[2] or match[1])
        if not 1 <= start <= end <= total:
            raise ValueError(f"ページ範囲は 1〜{total} の中で指定してください: {part}")
        result.update(range(start - 1, end))
    return sorted(result)


def file_hash(path: Path) -> str:
    """ファイル内容から識別用のSHA-256を作ります。同じPDFかを照合するためです。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def open_document(source: Path, pages: str) -> Document:
    """同名の別資料と混ざらないよう、PDFの内容から識別番号を作る。"""
    source_sha = file_hash(source)
    document_id = f"sha256:{source_sha}"
    metadata_pdf = PdfReader(str(source))
    if metadata_pdf.is_encrypted and metadata_pdf.decrypt("") == 0:
        raise ValueError("パスワード付きPDFです。解除したコピーを選んでください。")
    total_pages = len(metadata_pdf.pages)
    selected = parse_pages(pages, total_pages)
    # ページラベルはPDFの目次などに使う番号。紙面の印刷番号とは別に残す。
    try:
        labels = metadata_pdf.page_labels
    except Exception:
        labels = [str(i + 1) for i in range(total_pages)]
    return Document(source, document_id, total_pages, selected, labels)


def create_output_folder(source: Path, output_root: Path) -> Path:
    """同じPDFを読み直しても上書きしないよう、日時を付ける。"""
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_stem = re.sub(r"[^\w.-]+", "_", source.stem)[:70] or "document"
    run = output_root / f"{safe_stem}_{stamp}"
    run.mkdir()
    return run


# ============================================================
# 4. ページごとの読み取りと途中保存
# ============================================================


def check_cancelled(cancelled) -> None:
    """画面からの中止要求がある場合だけ処理を止める。"""
    if cancelled and cancelled():
        raise ExtractionCancelled(
            "読み取りを中止しました。途中の記録は checkpoint.jsonl に保存されています。"
        )


def read_pages(document, options, run, ocr_config, records, progress, cancelled):
    """1ページ終わるたびに記録を残す。中止時も完了したページ数が分かる。"""
    selected = document.selected
    total_pages = document.total_pages
    with (
        pdfplumber.open(document.source, laparams={"detect_vertical": True}) as pdf,
        ocr_session(ocr_config) as reader,
    ):
        for done, index in enumerate(selected, 1):
            check_cancelled(cancelled)
            page_started = time.perf_counter()
            if progress:
                progress(
                    done - 1,
                    len(selected),
                    f"PDF {index + 1} / {total_pages} ページを読み取り中…",
                )
            page = pdf.pages[index]
            try:
                record = read_page(page, index, document, run, options, reader, cancelled)
            finally:
                # 大きな資料でも読み終えたページをメモリに抱え続けない。
                page.close()

            record["elapsed_seconds"] = round(time.perf_counter() - page_started, 3)
            records.append(record)
            with (run / "checkpoint.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if progress:
                progress(
                    done, len(selected), f"PDF {index + 1} / {total_pages} ページ"
                )
            check_cancelled(cancelled)


def new_page_record(page, index: int, document: Document) -> dict:
    """読み取れなかった項目も、空欄や空のリストとして残す。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "document_id": document.document_id,
        "source_file": document.source.name,
        "pdf_page": index + 1,
        "pdf_page_label": document.labels[index],
        "printed_page": None,
        "printed_page_candidates": [],
        "width": round(page.width, 2),
        "height": round(page.height, 2),
        "coordinate_system": "PDF points, origin top-left",
        "raw_text": "",
        "layout_text": "",
        "text": "",
        "excluded_text": "",
        "lines": [],
        "heading_candidates": [],
        "table_candidates": [],
        "image_regions": [],
        "warnings": [],
        "errors": [],
        "reading_order": "top_to_bottom_left_to_right_candidate",
        "verified": False,
        "ocr_text": "",
        "ocr_results": [],
        "charts": [],
        "figures": [],
        "vision": None,
    }


def read_page(page, index, document, run, options, reader, cancelled) -> dict:
    """1ページを読む。表や画像の読み取りに失敗しても、取得済みの本文を残す。"""
    record = new_page_record(page, index, document)
    try:
        read_page_text(page, record)
        if options.tables:
            read_ruled_tables(page, record)
        try:
            enrich_page(
                document.source, page, record, run, reader,
                charts_enabled=options.charts, vision_model=options.vision_model,
                cancelled=cancelled, tables_enabled=options.tables,
            )
            # スキャン原稿では、紙面番号も画像の認識後に初めて読める。
            if record.get("text_source") == "ocr":
                (
                    record["printed_page"],
                    record["printed_page_candidates"],
                ) = detect_printed_page(record["lines"], page.height)
            if (
                record["table_candidates"]
                and "table_review" not in record["warnings"]
            ):
                record["warnings"].append("table_review")
        except Exception as exc:
            record["warnings"].append("enrichment_error")
            record["errors"].append(f"images: {type(exc).__name__}: {exc}")
    except Exception as exc:
        record["warnings"].append("page_error")
        record["errors"].append(f"{type(exc).__name__}: {exc}")
    return record


def read_page_text(page, record: dict) -> None:
    """文字の並び、印刷番号、画像の位置を記録し、目視確認が必要な箇所を示す。"""
    record["raw_text"] = page.extract_text() or ""
    record["layout_text"] = page.extract_text(layout=True) or ""
    record["lines"] = extract_lines(page)
    record["printed_page"], record["printed_page_candidates"] = (
        detect_printed_page(record["lines"], page.height)
    )
    record["image_regions"] = [
        {
            "bbox": [
                round(img[k], 2) for k in ("x0", "top", "x1", "bottom")
            ],
            "pixel_size": list(img.get("srcsize", [])),
        }
        for img in page.images
    ]
    if not record["raw_text"].strip():
        record["warnings"].append("needs_ocr")
    if "\ufffd" in record["raw_text"] or "(cid:" in record["raw_text"]:
        record["warnings"].append("replacement_characters")
    if record["image_regions"] or any(
        re.match(r"^図\s*\d", l["text"]) for l in record["lines"]
    ):
        record["warnings"].append("figure_review")
    if (
        sum(
            l["parallel_segments"]
            for l in record["lines"]
            if l["zone"] == "body"
        )
        >= 4
    ):
        record["warnings"].append("layout_review")


# ============================================================
# 5. 本文・見出し・紙面番号の判定
# ============================================================


def normalized(text: str) -> str:
    """比較用に文字の幅と空白をそろえます。原文の保存内容は変えません。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def bbox_of(chars: list[dict]) -> list[float]:
    """文字の集まりを囲む範囲を [左, 上, 右, 下] で返します。"""
    return [
        round(min(c["x0"] for c in chars), 2),
        round(min(c["top"] for c in chars), 2),
        round(max(c["x1"] for c in chars), 2),
        round(max(c["bottom"] for c in chars), 2),
    ]


def margin_zone(c: dict, w: float, h: float) -> str:
    # Zones only propose candidates in standard mode. The explicit whitepaper
    # profile excludes them, without deleting them from lines/raw_text.
    """文字が本文・上下左右の余白のどこにあるかを返します。
    ここでは位置の候補だけを決め、除外するかは後で判断します。"""
    if c["bottom"] < h * 0.08:
        return "top"
    if c["top"] > h * 0.955:
        return "bottom"
    if c["x1"] < w * 0.06:
        return "left"
    if c["x0"] > w * 0.94:
        return "right"
    return "body"


def chars_text(chars: list[dict]) -> str:
    """位置順に文字をつなぎ、必要な単語間の空白を補います。"""
    out = []
    previous = None
    for c in sorted(chars, key=lambda c: c["x0"]):
        t = c["text"]
        if previous and out and not out[-1].endswith(" ") and not t.startswith(" "):
            gap = c["x0"] - previous["x1"]
            if gap > max(1.5, min(c["size"], previous["size"]) * 0.22):
                out.append(" ")
        out.append(t)
        previous = c
    return "".join(out).strip()


def extract_lines(page) -> list[dict]:
    """PDFの1ページから文字の行を作り、座標と文字サイズを付けます。
    返り値は行の辞書の一覧です。見出しや余白の最終判定は後で行います。"""
    result = []
    for zone in ("body", "top", "bottom", "left", "right"):
        filtered = page.filter(
            lambda obj: obj.get("object_type") != "char"
            or margin_zone(obj, page.width, page.height) == zone
        )
        for original in filtered.extract_text_lines(
            return_chars=True, x_tolerance=2, y_tolerance=3
        ):
            chars = sorted(original["chars"], key=lambda c: c["x0"])
            if not chars:
                continue
            segments = [[]]
            for c in chars:
                if segments[-1]:
                    prev = segments[-1][-1]
                    gap = c["x0"] - prev["x1"]
                    separate_style = gap > 1 and abs(c["size"] - prev["size"]) >= 2
                    if (
                        gap > max(14, min(c["size"], prev["size"]) * 1.6)
                        or separate_style
                    ):
                        segments.append([])
                segments[-1].append(c)
            for segment in segments:
                text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", chars_text(segment))
                if not text:
                    continue
                result.append(
                    {
                        "text": text,
                        "bbox": bbox_of(segment),
                        "font_size": round(
                            statistics.median(c["size"] for c in segment), 2
                        ),
                        "fonts": sorted(set(c["fontname"] for c in segment)),
                        "zone": zone,
                        "role": "text",
                        "excluded_reason": None,
                        "parallel_segments": len(segments) > 1,
                    }
                )
    result.sort(key=lambda l: (round(l["bbox"][1] / 3), l["bbox"][0]))
    for i, line in enumerate(result):
        line["line_id"] = f"p{page.page_number:04d}-l{i + 1:04d}"
    return result


def detect_printed_page(
    lines: list[dict], height: float
) -> tuple[str | None, list[dict]]:
    """ページ下部から紙面に印刷された番号を探します。
    番号を一つに決められない場合は None と候補一覧を返します。"""
    candidates = []
    for line in lines:
        text = unicodedata.normalize("NFKC", line["text"]).strip()
        if line["bbox"][1] > height * 0.93 and re.fullmatch(
            r"\d{1,4}|[IVXLCDMivxlcdm]{1,8}", text
        ):
            candidates.append(
                {"value": text, "line_id": line["line_id"], "bbox": line["bbox"]}
            )
    distinct = {c["value"] for c in candidates}
    return (next(iter(distinct)) if len(distinct) == 1 else None), candidates


def classify_lines(record: dict, repeated: set[tuple[str, str]], profile: str):
    """本文・見出し候補・余白を分類し、recordをその場で更新します。
    分離した余白文字も残し、原文を失わないようにします。"""
    lines = record["lines"]
    page_number_ids = {c["line_id"] for c in record["printed_page_candidates"]}
    sizes = [
        line["font_size"]
        for line in lines
        if line["zone"] == "body" and len(line["text"]) > 20
    ]
    # 表の小さな文字が多数あっても、本文まで大見出しにしない。
    prose = [l["font_size"] for l in lines if l["zone"] == "body" and len(l["text"]) > 20
             and not any(t["bbox"][1] <= (l["bbox"][1] + l["bbox"][3]) / 2 <= t["bbox"][3]
                         and t["bbox"][0] <= (l["bbox"][0] + l["bbox"][2]) / 2 <= t["bbox"][2]
                         for t in record.get("table_candidates", []))]
    if len(prose) >= 3:
        sizes = prose
    typical_size = statistics.median(sizes) if sizes else 10
    headings = []
    for line in lines:
        text = line["text"]
        key = normalized(text)
        if line["line_id"] in page_number_ids and record["printed_page"] is not None:
            line["role"] = "page_number"
            line["excluded_reason"] = "printed_page_number"
        elif line["zone"] != "body" and (
            (line["zone"], key) in repeated or profile == "whitepaper"
        ):
            line["role"] = "margin"
            line["excluded_reason"] = (
                "whitepaper_margin" if profile == "whitepaper" else "repeated_margin"
            )
        elif re.match(r"^(図|表)\s*[0-9０-９]+", text):
            line["role"] = (
                "figure_caption" if text.startswith("図") else "table_caption"
            )
        elif re.match(r"^(資料|出所|出典|備考|注[：:0-9０-９])", text):
            line["role"] = "note_candidate"
        else:
            level = None
            if re.match(r"^第[0-9一二三四五六七八九十]+部", key):
                level = "part"
            elif re.match(r"^第[0-9一二三四五六七八九十]+章", key):
                level = "chapter"
            elif re.match(r"^第[0-9一二三四五六七八九十]+節", key):
                level = "section"
            elif (
                re.match(
                    r"^(\d+[.、](?!\d)\s*\S|[（(]\d+[)）]\s*\S)",
                    unicodedata.normalize("NFKC", text),
                )
                and len(text) < 130
            ):
                level = "subheading"
            elif key == "コラム":
                level = "column"
            font_heading = (
                4 <= len(text) <= 130
                and line["font_size"] >= typical_size * 1.15
                and not text.endswith(("、", "。", "，", "．"))
                and bool(re.search(r"[A-Za-zぁ-んァ-ヶ一-龯]", text))
            )
            if level or font_heading:
                line["role"] = "heading_candidate"
                headings.append(
                    {
                        "text": text,
                        "level": level or "unknown",
                        "line_id": line["line_id"],
                        "bbox": line["bbox"],
                        "method": "pattern" if level else "font_size",
                        "verified": False,
                    }
                )
    record["heading_candidates"] = headings
    record["text"] = "\n".join(l["text"] for l in lines if not l["excluded_reason"])
    record["excluded_text"] = "\n".join(
        l["text"] for l in lines if l["excluded_reason"]
    )
    record["body_font_size_estimate"] = typical_size
    if profile == "whitepaper" and record["excluded_text"]:
        record["warnings"].append("margin_profile")


def organize_text(records: list[dict], profile: str) -> None:
    """同じページに何度出ても1回と数え、ページをまたぐ繰り返しだけを探す。"""
    occurrences = Counter()
    for record in records:
        occurrences.update(
            {
                (line["zone"], normalized(line["text"]))
                for line in record["lines"]
                if line["zone"] != "body"
            }
        )
    repeated = {key for key, count in occurrences.items() if count >= MIN_MARGIN_PAGES}
    for record in records:
        classify_lines(record, repeated, profile)
        if (
            record.get("text_source") != "ocr"
            and record.get("ocr_text", "").strip()
        ):
            record["text"] += (
                "\n\n[画像からの文字認識・要確認]\n" + record["ocr_text"].strip()
            )


# ============================================================
# 6. 罫線から表を読み、見出しと数値を対応付ける
# ============================================================


def read_ruled_tables(page, record: dict) -> None:
    """囲み枠を表と間違えないよう、2行2列以上の候補を残す。"""
    try:
        for table in page.find_tables():
            rows, vertical_cells = read_table_rows(table)
            if (
                len(rows) < 2
                or max((len(row) for row in rows), default=0) < 2
                # 目盛り線だけでも表に見える。表全体が空の場合だけ除外し、途中の空欄は残す。
                or not any((cell or "").strip() for row in rows for cell in row)
            ):
                continue
            record["table_candidates"].append(
                {
                    "bbox": [round(v, 2) for v in table.bbox],
                    "rows": rows,
                    "method": "ruled_lines",
                    "vertical_cells": vertical_cells,
                    "verified": False,
                }
            )
        if record["table_candidates"]:
            record["warnings"].append("table_review")
    except Exception as exc:
        record["warnings"].append("table_error")
        record["errors"].append(
            f"table: {type(exc).__name__}: {exc}"
        )


def combine_headers(table, rows):
    """セルの実際の幅で、上段の親見出しがどの下段列にかかるか確かめる。"""
    if len(rows) < 3 or not any(v is None for v in rows[0]):
        return rows
    first, second = table.rows[:2]
    names = list(rows[0])
    merged = False
    for i, cell in enumerate(first.cells):
        if not cell or not rows[0][i]:
            continue
        children = [j for j, c in enumerate(second.cells)
                    if c and c[0] >= cell[0] - .5 and c[2] <= cell[2] + .5
                    and abs(c[1] - cell[3]) < .5]
        if not children:
            continue
        # 数値データや通常の行は見出しに繰り上げない。
        if any(not rows[1][j] or len(rows[1][j]) > 24 or re.search(r"\d", rows[1][j])
               for j in children):
            return rows
        merged |= len(children) > 1
        for j in children:
            parent = re.sub(r"\s+", "", rows[0][i])
            names[j] = parent + " ／ " + rows[1][j].strip()
    if merged and all(names) and any(c is None for c in second.cells):
        return [names, *rows[2:]]
    return rows


def read_table_rows(table):
    """背の高いセルを調べ、文字が縦に並ぶ場合だけ右の列から読み直します。"""
    rows = [[re.sub(r"[\x00-\x08\x0b-\x1f]", "", value) if value else value
             for value in row] for row in table.extract()]
    corrected = []
    for i, row in enumerate(table.rows):
        for j, cell in enumerate(row.cells):
            if not cell or not rows[i][j] or "\n" not in rows[i][j]:
                continue
            left, top, right, bottom = cell
            if bottom - top < (right - left) * 1.15:
                continue
            # 文字の中心がセル内にあるものだけを使い、隣の列や空欄は動かさない。
            chars = [c for c in table.page.chars if c["text"].strip()
                     and left <= (c["x0"] + c["x1"]) / 2 < right
                     and top <= (c["top"] + c["bottom"]) / 2 < bottom]
            if len(chars) < 2 or not re.search(r"[ぁ-んァ-ヶ一-龯]", rows[i][j]):
                continue
            size = statistics.median(c["height"] for c in chars)
            columns = []
            for c in sorted(chars, key=lambda c: -c["x0"]):
                if not columns or columns[-1][0]["x0"] - c["x0"] > size * .35:
                    columns.append([])
                columns[-1].append(c)
            # 通常の横書きの折り返しと区別する。縦書きは列間に余白がある。
            if max(map(len, columns)) < max(2, len(columns) * 2):
                continue
            if any(a[0]["x0"] - b[0]["x0"] < size * 1.1 for a, b in zip(columns, columns[1:])):
                continue
            for col in columns:
                col.sort(key=lambda c: c["top"])
            steps = [b["top"] - a["top"] for col in columns for a, b in zip(col, col[1:])]
            if not steps or not all(.65 * size <= step <= (2.5 if len(columns) == 1 else 1.4) * size for step in steps):
                continue
            value = "".join(c["text"] for col in columns for c in col)
            if Counter(value) == Counter(re.sub(r"\s", "", rows[i][j])):
                rows[i][j] = value
                corrected.append([i + 1, j + 1])
    return combine_headers(table, rows), corrected


# ============================================================
# 7. 画像の文字、表、グラフをページの記録に加える
# ============================================================


def enrich_page(
    source,
    page,
    record,
    run,
    ocr_config,
    charts_enabled,
    vision_model=None,
    cancelled=None,
    tables_enabled=True,
):
    """1ページのrecordにOCR・表・グラフ・画像AIの結果を追加します。

    返り値はありません。recordを更新し、切り出した画像をrun内に保存します。
    一部の認識が失敗しても、エラーを記録して取得済みの結果を残します。"""
    record.update(
        {"ocr_text": "", "ocr_results": [], "charts": [], "figures": [], "vision": None}
    )
    if charts_enabled:
        record["charts"] = native_charts(page, record["lines"])
    captions = [l for l in record["lines"] if re.match(r"^図\s*\d", l["text"])]
    for caption in captions:
        figure_id = re.match(r"^(図\s*\d+[\-－ー]\d+)", caption["text"])
        record["figures"].append(
            {
                "title": caption["text"],
                "caption_bbox": caption["bbox"],
                "figure_id": figure_id[1] if figure_id else None,
                "verified": False,
            }
        )
    regions = select_ocr_regions(page, record)
    image = None
    # 保存済みデータとの互換性のため、自動で処理したことを記録する。
    record["ocr_mode"] = "auto"
    record["ocr_candidates"] = len(regions)
    try:
        if (regions and ocr_config.get("available")) or vision_model:
            image = render_page(source, record["pdf_page"], OCR_RENDER_SCALE)
        if regions and not ocr_config.get("available"):
            record["warnings"].append("ocr_unavailable")
            record["errors"].append(
                ocr_config.get("error", "OCRエンジンがありません。")
            )
        elif regions:
            read_image_regions(
                image, regions, page, record, run, ocr_config,
                tables_enabled, charts_enabled, captions, cancelled,
            )
        merge_ocr_lines(record)
        if record["ocr_text"].strip():
            record["warnings"].append("ocr_review")
            if "needs_ocr" in record["warnings"]:
                record["warnings"].remove("needs_ocr")
        if charts_enabled and (captions or record["charts"]):
            record["warnings"].append(
                "chart_estimate" if any(c.get("source") == "pdf_geometry" for c in record["charts"])
                else "chart_review" if record["charts"] else "chart_unresolved"
            )
        if vision_model:

            (run / "images").mkdir(exist_ok=True)
            target = run / "images" / f'p{record["pdf_page"]:04d}_vision.png'
            image.save(target)
            try:
                record["vision"] = analyze(target, vision_model)
                record["warnings"].append("vision_review")
            except Exception as exc:
                record["vision"] = {
                    "status": "error",
                    "error": str(exc),
                    "model": vision_model,
                }
                record["warnings"].append("vision_failed")
    finally:
        if image is not None:
            image.close()
    record["warnings"] = list(dict.fromkeys(record["warnings"]))


def select_ocr_regions(page, record):
    """全画像を対象にし、文字も画像も取り出せない場合はページ全体を読む。"""
    whole_page = [0, 0, page.width, page.height]

    regions = []
    seen = set()
    for image in record["image_regions"]:
        left, top, right, bottom = image["bbox"]
        # 余白の外にはみ出した画像は、実際にページに見えている範囲で読む。
        box = (max(0, left), max(0, top), min(page.width, right), min(page.height, bottom))
        if box[0] >= box[2] or box[1] >= box[3] or box in seen:
            continue
        seen.add(box)
        regions.append(list(box))

    if not regions and not record["raw_text"].strip():
        # 文字の輪郭が図形になったPDFなど、直接取り出せる文字も画像もない場合。
        return [whole_page]
    return regions


def read_image_regions(
    image, regions, page, record, run, ocr_config,
    tables_enabled, charts_enabled, captions, cancelled,
):
    """対象の画像を1枚ずつ読み取る。1枚の失敗で残りの画像を飛ばさない。"""
    (run / "images").mkdir(exist_ok=True)
    for index, box in enumerate(regions):
        if cancelled and cancelled():
            break
        px = [
            max(0, box[0] / page.width * image.width),
            max(0, box[1] / page.height * image.height),
            min(image.width, box[2] / page.width * image.width),
            min(image.height, box[3] / page.height * image.height),
        ]
        # 1ピクセルより細い画像も、少なくとも1ピクセルを切り出す。
        x0, y0, x1, y1 = map(int, px)
        crop = image.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
        filename = f'p{record["pdf_page"]:04d}_ocr{index + 1:02d}.png'
        target = run / "images" / filename
        try:
            # 罫線は元の画像で調べ、文字は罫線を薄くした画像で読む。
            result = recognize_crop(crop, target, ocr_config)
            sx = (box[2] - box[0]) / crop.width
            sy = (box[3] - box[1]) / crop.height
            words = [
                {**w, "bbox": scale_bbox(w["bbox"], sx, sy, (box[0], box[1]))}
                for w in result["words"]
            ]
            result.update(
                {"bbox": box, "image": "images/" + filename, "words": words}
            )
            record["ocr_results"].append(result)
            if tables_enabled:
                add_image_tables(crop, words, box, sx, sy, record)

            # PDFの図形から直接読めたグラフは、ここで重ねて追加しない。
            if charts_enabled and not record["charts"]:
                rects = [
                    {"bbox": scale_bbox(r["bbox"], sx, sy, (box[0], box[1]))}
                    for r in raster_bar_rectangles(crop)
                ]
                record["charts"].extend(
                    extract_bar_charts(
                        rects, words, page.width, page.height, captions, "ocr"
                    )
                )
        except Exception as exc:
            record["warnings"].append("ocr_failed")
            record["errors"].append(f"OCR: {type(exc).__name__}: {exc}")
        finally:
            crop.close()


def recognize_crop(crop, target: Path, ocr_config: dict) -> dict:
    """原画像と文字認識用の画像を別々に保存して、後から見比べられるようにする。"""
    crop.save(target)
    prepared = prepare_ocr_image(crop)
    prepared_path = target.with_name(target.stem + "_prepared.png")
    try:
        prepared.save(prepared_path)
    finally:
        prepared.close()
    result = read_image(prepared_path, ocr_config)
    result["ocr_input"] = "images/" + prepared_path.name
    return result


def add_image_tables(crop, words, box, sx, sy, record):
    """画像内の罫線に沿って文字をマスに入れ、表の位置をPDF上の座標に戻す。"""
    # 例　左端が100で横倍率が0.5の切り抜きなら、PDFの位置110は画像の20ピクセル目。
    pixel_words = [
        {
            **w,
            "bbox": [
                (w["bbox"][0] - box[0]) / sx,
                (w["bbox"][1] - box[1]) / sy,
                (w["bbox"][2] - box[0]) / sx,
                (w["bbox"][3] - box[1]) / sy,
            ],
        }
        for w in words
    ]
    for table in extract_image_tables(crop, pixel_words):
        table["bbox"] = scale_bbox(table["bbox"], sx, sy, (box[0], box[1]))
        # PDFの罫線から同じ表が見つかっていれば、二重に登録しない。
        already_found = any(
            sum(abs(a - b) for a, b in zip(table["bbox"], other["bbox"])) < TABLE_EDGE_TOLERANCE
            for other in record["table_candidates"]
        )
        if not already_found:
            record["table_candidates"].append(table)


def scale_bbox(box, sx, sy, offset=(0, 0)):
    """画像上の範囲を、倍率と開始位置を使ってPDF上の範囲に変換します。
    boxは[左, 上, 右, 下]、sx・syは横・縦の倍率、offsetは切り出し元の位置です。"""
    return [
        round(box[0] * sx + offset[0], 2),
        round(box[1] * sy + offset[1], 2),
        round(box[2] * sx + offset[0], 2),
        round(box[3] * sy + offset[1], 2),
    ]


def overlaps(a, b):
    """同じ文字列が別の行にある場合は残す。面積が半分以上重なる場合だけ照合。"""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
    return smaller > 0 and width * height >= smaller * .5


def ocr_line_key(text: str) -> str:
    """重複の判定用に全角・半角、空白、英字の大小、記号の違いをそろえます。"""
    return normalized(text).casefold().replace("−", "-").replace("〜", "~")


def merge_ocr_lines(record):
    """本文や別の画像と同じ位置で読めた行を一度だけ本文に加える。元のOCRは残す。"""
    native = record["lines"]
    seen = list(native)
    added = []
    duplicates = 0
    for line in build_ocr_lines(record):
        text = ocr_line_key(line["text"])
        if not text:
            continue
        if any(ocr_line_key(prev["text"]) == text and overlaps(prev["bbox"], line["bbox"])
               for prev in seen):
            duplicates += 1
            continue
        seen.append(line)
        added.append(line)
    record["ocr_duplicates"] = duplicates
    record["ocr_text"] = "\n".join(row["text"] for row in added)
    if not native and added:
        record["lines"] = added
        record["text_source"] = "ocr"
    else:
        # 混在ページでは短い本文やページ番号も上書きしない。
        record["text_source"] = "pdf_text"


def build_ocr_lines(record):
    """OCRの単語を行にまとめ、上から下へ並べた一覧を返します。
    画像由来だと分かるsourceを付け、PDF内の元の文字と区別します。"""
    lines = []
    for region in record["ocr_results"]:
        grouping = {}
        for w in region["words"]:
            grouping.setdefault(w["line"], []).append(w)
        for group in grouping.values():
            b = [
                min(w["bbox"][0] for w in group),
                min(w["bbox"][1] for w in group),
                max(w["bbox"][2] for w in group),
                max(w["bbox"][3] for w in group),
            ]
            lines.append(
                {
                    "text": join_words(group),
                    "bbox": b,
                    "font_size": b[3] - b[1],
                    "fonts": [],
                    "zone": "body",
                    "role": "ocr_text",
                    "excluded_reason": None,
                    "parallel_segments": False,
                    "source": "ocr",
                }
            )
    lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    for i, line in enumerate(lines):
        line["line_id"] = f'p{record["pdf_page"]:04d}-ocr{i + 1:04d}'
    return lines


# ============================================================
# 8. ファイルの保存と処理結果の集計
# ============================================================


def write_json(path, value):
    """辞書や一覧を、日本語を読めるJSONファイルとして保存します。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_results(run: Path, records: list[dict]) -> None:
    """画面用のJSON、1行1ページのJSONL、本文、表とグラフのCSVを書き出す。"""
    write_csv_exports(run, records)
    write_json(run / "pages.json", records)
    with (run / "pages.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (run / "extracted.txt").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                f"\n===== PDF {record['pdf_page']} / 紙面 {record['printed_page'] or '不明'} =====\n{record['text']}\n"
            )


def build_summary(document, records, options, ocr_config, started) -> dict:
    """処理した件数と、読み取りエラーがあったページをまとめる。"""
    counts = Counter(w for record in records for w in set(record["warnings"]))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "document_id": document.document_id,
        "source_file": document.source.name,
        "source_sha256": document.document_id.removeprefix("sha256:"),
        "source_bytes": document.source.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pdf_total_pages": document.total_pages,
        "selected_pages": [i + 1 for i in document.selected],
        "processed_pages": len(records),
        "successful_pages": sum("page_error" not in r["warnings"] for r in records),
        "error_pages": [
            r["pdf_page"] for r in records if "page_error" in r["warnings"]
        ],
        "text_characters": sum(len(r["text"]) for r in records),
        "printed_pages_detected": sum(
            r["printed_page"] is not None for r in records
        ),
        "heading_candidates": sum(len(r["heading_candidates"]) for r in records),
        "table_candidates": sum(len(r["table_candidates"]) for r in records),
        "charts": sum(len(r["charts"]) for r in records),
        "chart_values": sum(
            sum(i["value"] is not None for i in c["items"])
                + sum(i.get("amount") is not None for i in c["items"])
                + int(c.get("total") is not None)
            for r in records
            for c in r["charts"]
        ),
        "estimated_chart_values": sum(
            i.get("estimated_value") is not None
            for r in records for c in r["charts"] for i in c["items"]
        ),
        "ocr_pages": sum(bool(r["ocr_results"]) for r in records),
        "ocr_regions": sum(len(r["ocr_results"]) for r in records),
        "ocr_duplicates": sum(r.get("ocr_duplicates", 0) for r in records),
        "vision_pages": sum(bool(r["vision"]) for r in records),
        "ocr_environment": ocr_config,
        "warning_counts": dict(counts),
        "warning_labels": WARNING_LABELS,
        "settings": {
            "profile": options.profile,
            "tables": options.tables,
            "ocr": "auto",
            "charts": options.charts,
            "vision_model": options.vision_model,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "verification": "Automatic candidates only; compare important passages with original PDF.",
    }
    summary["pages_with_processing_errors"] = [
        r["pdf_page"]
        for r in records
        if r["errors"] or (r.get("vision") or {}).get("status") == "error"
    ]
    return summary


def write_csv_exports(run, records):
    """グラフと表をExcelでも開けるCSVに保存します。
    表は1セル1行とし、元の行番号・列番号・出典ページを保持します。"""

    def safe(value):
        """CSV内の文字が表計算ソフトで数式として実行されるのを防ぎます。"""
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    with (run / "charts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pdf_page",
                "printed_page",
                "chart",
                "title",
                "series",
                "label",
                "printed_value",
                "unit_text",
                "source",
                "verified",
                "estimated_value",
                "chart_type",
                "amount",
                "amount_unit",
            ]
        )
        for r in records:
            for n, chart in enumerate(r["charts"], 1):
                for item in chart["items"]:
                    writer.writerow(
                        map(
                            safe,
                            [
                                r["pdf_page"],
                                r["printed_page"],
                                n,
                                chart.get("title"),
                                item.get("series", chart.get("series")),
                                item["label"],
                                item["printed_value"],
                                item.get("unit", chart.get("unit_text")),
                                item.get("value_source"),
                                False,
                                item.get("estimated_value"),
                                item.get("kind", chart.get("chart_type")),
                                item.get("amount_printed"),
                                chart.get("amount_unit") if item.get("amount") is not None else None,
                            ],
                        )
                    )
                # 総額は内訳の割合と区別し、独立した行に記録する。
                total = chart.get("total")
                if total:
                    writer.writerow(map(safe, [
                        r["pdf_page"], r["printed_page"], n, chart.get("title"),
                        chart.get("series"), total["label"], None, None,
                        total["value_source"], False, None, chart["chart_type"],
                        total["value"], total["unit"],
                    ]))
    with (run / "tables.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pdf_page",
                "printed_page",
                "table",
                "row",
                "column",
                "text",
                "method",
                "verified",
            ]
        )
        for r in records:
            for n, table in enumerate(r["table_candidates"], 1):
                for row, cells in enumerate(table["rows"], 1):
                    for col, value in enumerate(cells, 1):
                        writer.writerow(
                            map(
                                safe,
                                [
                                    r["pdf_page"],
                                    r["printed_page"],
                                    n,
                                    row,
                                    col,
                                    value,
                                    table["method"],
                                    False,
                                ],
                            )
                        )


# ============================================================
# 9. コマンドから実行する場合の入口
# ============================================================


def main():
    """起動引数を読み取り、PDF読み取りを実行します。終了コードで成功・失敗を伝えます。"""
    parser = argparse.ArgumentParser(
        description="PDFから本文・見出し候補・ページ番号を抽出します。"
    )
    parser.add_argument("pdf")
    parser.add_argument("--output", default="output")
    parser.add_argument("--pages", default="all", help="all または 1-10,95-97")
    parser.add_argument(
        "--profile", choices=["standard", "whitepaper"], default="standard"
    )
    parser.add_argument("--no-tables", action="store_true")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument(
        "--vision-model", help="Optional installed local Ollama vision model"
    )
    args = parser.parse_args()
    try:
        directory, summary = extract_pdf(
            args.pdf,
            args.output,
            args.pages,
            args.profile,
            not args.no_tables,
            progress=lambda n, total, text: print(f"[{n}/{total}] {text}", flush=True),
            charts=not args.no_charts,
            vision_model=args.vision_model,
        )
    except (Exception, KeyboardInterrupt) as exc:
        print(f"読み取りを完了できませんでした: {exc}", file=sys.stderr)
        return 1
    print(f"保存先: {directory}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["pages_with_processing_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
