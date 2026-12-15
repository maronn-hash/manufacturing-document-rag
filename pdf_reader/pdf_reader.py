"""PDF読み取り全体の進行係。

入力：PDFの場所と対象ページ、読み取り設定。
出力：新しい結果フォルダーと処理件数の一覧。
文字・表・グラフに出典を付けて保存します。中心になる関数は extract_pdf です。"""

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
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pdfplumber
from pypdf import PdfReader

from images import (
    analyze, image_grid, extract_bar_charts, extract_image_tables, join_words,
    local_vision_models, native_charts, ocr_session, ocr_status, prepare_ocr_image,
    raster_bar_rectangles, read_image, render_page,
)

# 目次　1 設定と本文　2 全体の進行　3 画像の読み取り範囲　4 保存　5 コマンド操作
# 最初に extract_pdf を検索すると、処理の順番をまとめて確認できます。


# ── 1　設定・本文・見出し・出典ページ ────────────────────────────────

SCHEMA_VERSION = "2.4"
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
    "chart_review": "棒グラフの項目と印字値を抽出しました。未読の値は空欄です。原文で確認してください。",
    "chart_estimate": "折れ線と積み上げ棒は、目盛りと図形から求めた概算です。引用前に元の統計を確認してください。",
    "chart_unresolved": "図の見出しがありますが、数値を取り出せませんでした。原文や画像AIの結果を確認してください。",
    "vision_review": "ローカル画像AIの読み取り結果です。誤読や推測が含まれ得るため、別欄に保存しています。",
    "vision_failed": "ローカル画像AIの処理に失敗しました。本文・OCRなどの結果は保存しています。",
    "enrichment_error": "画像・グラフ処理の一部で問題が発生しました。エラー内容を確認してください。",
}


class ExtractionCancelled(Exception):
    pass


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
        line["line_id"] = f"p{page.page_number:04d}-l{i+1:04d}"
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
    prose = [l["font_size"] for l in lines if l["zone"]=="body" and len(l["text"])>20
             and not any(t["bbox"][1] <= (l["bbox"][1]+l["bbox"][3])/2 <= t["bbox"][3]
                         and t["bbox"][0] <= (l["bbox"][0]+l["bbox"][2])/2 <= t["bbox"][2]
                         for t in record.get("table_candidates",[]))]
    if len(prose)>=3:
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
                and not text.endswith(("、","。","，","．"))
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


def file_hash(path: Path) -> str:
    """ファイル内容から識別用のSHA-256を作ります。同じPDFかを照合するためです。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()




# ── 2　全体の進行　ここから読み始める ────────────────────────────────

def combine_headers(table, rows):
    """セルの実際の幅で、上段の親見出しがどの下段列にかかるか確かめる。"""
    if len(rows)<3 or not any(v is None for v in rows[0]):
        return rows
    first, second = table.rows[:2]
    names = list(rows[0])
    merged = False
    for i, cell in enumerate(first.cells):
        if not cell or not rows[0][i]:
            continue
        children = [j for j,c in enumerate(second.cells)
                    if c and c[0]>=cell[0]-.5 and c[2]<=cell[2]+.5
                    and abs(c[1]-cell[3])<.5]
        if not children:
            continue
        # 数値データや通常の行は見出しに繰り上げない。
        if any(not rows[1][j] or len(rows[1][j])>24 or re.search(r"\d", rows[1][j])
               for j in children):
            return rows
        merged |= len(children)>1
        for j in children:
            parent = re.sub(r"\s+", "",rows[0][i])
            names[j] = parent+" ／ "+rows[1][j].strip()
    if merged and all(names) and any(c is None for c in second.cells):
        return [names,*rows[2:]]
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
                     and left <= (c["x0"]+c["x1"])/2 < right
                     and top <= (c["top"]+c["bottom"])/2 < bottom]
            if len(chars) < 2 or not re.search(r"[ぁ-んァ-ヶ一-龯]", rows[i][j]):
                continue
            size = statistics.median(c["height"] for c in chars)
            columns = []
            for c in sorted(chars, key=lambda c: -c["x0"]):
                if not columns or columns[-1][0]["x0"] - c["x0"] > size * .35:
                    columns.append([])
                columns[-1].append(c)
            # 通常の横書きの折り返しと区別する。縦書きは列間に余白がある。
            if max(map(len, columns)) < max(2, len(columns)*2):
                continue
            if any(a[0]["x0"]-b[0]["x0"] < size*1.1 for a,b in zip(columns,columns[1:])):
                continue
            for col in columns:
                col.sort(key=lambda c: c["top"])
            steps = [b["top"] - a["top"] for col in columns for a,b in zip(col,col[1:])]
            if not steps or not all(.65*size <= step <= (2.5 if len(columns)==1 else 1.4)*size for step in steps):
                continue
            value = "".join(c["text"] for col in columns for c in col)
            if Counter(value) == Counter(re.sub(r"\s", "", rows[i][j])):
                rows[i][j] = value
                corrected.append([i+1, j+1])
    return combine_headers(table, rows), corrected


def extract_pdf(
    source: str | Path,
    output_root: str | Path,
    pages: str = "all",
    profile: str = "standard",
    tables: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    ocr_mode: str = "auto",
    charts: bool = True,
    vision_model: str | None = None,
) -> tuple[Path, dict]:
    """指定したPDFを読み取り、保存先フォルダーと処理結果の辞書を返します。

    流れ：設定確認 → ページごとの文字・図表抽出 → 余白整理 → JSON・CSV保存。
    progressは進捗通知、cancelledは中止要求の確認に使う関数です。
    毎回新しいフォルダーを作り、原本や以前の結果を上書きしません。"""
    # 1. 入力と設定を確認し、同じ文書かを照合するためのIDを準備します。
    source = Path(source).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"PDFが見つかりません: {source}")
    if profile not in ("standard", "whitepaper"):
        raise ValueError("未知の余白設定です。")
    if ocr_mode not in ("off", "auto", "always", "tables"):
        raise ValueError("OCR設定は auto / always / tables / off で指定してください。")
    if vision_model:

        if vision_model not in local_vision_models()["models"]:
            raise ValueError(
                "画像対応のローカルOllamaモデルがありません。画像AIなしで実行できます。"
            )
    started = time.perf_counter()
    source_sha = file_hash(source)
    document_id = f"sha256:{source_sha}"
    metadata_pdf = PdfReader(str(source))
    if metadata_pdf.is_encrypted and metadata_pdf.decrypt("") == 0:
        raise ValueError("パスワード付きPDFです。解除したコピーを選んでください。")
    total_pages = len(metadata_pdf.pages)
    selected = parse_pages(pages, total_pages)

    ocr_config = (
        ocr_status() if ocr_mode != "off" else {"available": False, "engine": None}
    )
    try:
        labels = metadata_pdf.page_labels
    except Exception:
        labels = [str(i + 1) for i in range(total_pages)]
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_stem = re.sub(r"[^\w.-]+", "_", source.stem)[:70] or "document"
    run = output_root / f"{safe_stem}_{stamp}"
    # 2. 今回専用の保存先を作り、以前の結果を保持します。
    run.mkdir()
    records = []
    status_file = run / "status.json"

    def write_json(path, value):
        """辞書や一覧を、日本語を読めるJSONファイルとして保存します。"""
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    write_json(status_file, {"status": "running", "document_id": document_id})
    try:
        # 3. 各ページから文字・表を取り出し、OCRやグラフ処理を加えます。
        with pdfplumber.open(source, laparams={"detect_vertical": True}) as pdf, ocr_session(ocr_config) as reader:
            for done, index in enumerate(selected, 1):
                if cancelled and cancelled():
                    raise ExtractionCancelled(
                        "読み取りを中止しました。途中の記録は checkpoint.jsonl に保存されています。"
                    )
                page_started = time.perf_counter()
                if progress:
                    progress(
                        done - 1,
                        len(selected),
                        f"PDF {index+1} / {total_pages} ページを読み取り中…",
                    )
                page = pdf.pages[index]
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "document_id": document_id,
                    "source_file": source.name,
                    "pdf_page": index + 1,
                    "pdf_page_label": labels[index],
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
                try:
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
                    if tables:
                        try:
                            for table in page.find_tables():
                                rows, vertical_cells = read_table_rows(table)
                                if (
                                    len(rows) < 2
                                    or max((len(row) for row in rows), default=0) < 2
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
                    try:
                        enrich_page(
                            source,
                            page,
                            record,
                            run,
                            ocr_mode,
                            reader,
                            charts,
                            vision_model,
                            cancelled,
                            tables_enabled=tables,
                        )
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
                finally:
                    page.close()
                record["elapsed_seconds"] = round(time.perf_counter() - page_started, 3)
                records.append(record)
                with (run / "checkpoint.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                if progress:
                    progress(
                        done, len(selected), f"PDF {index+1} / {total_pages} ページ"
                    )
                if cancelled and cancelled():
                    raise ExtractionCancelled(
                        "読み取りを中止しました。途中の記録は checkpoint.jsonl に保存されています。"
                    )
        # 4. 複数ページに繰り返す余白を見つけ、本文と分けます。
        occurrences = Counter()
        for record in records:
            occurrences.update(
                {
                    (line["zone"], normalized(line["text"]))
                    for line in record["lines"]
                    if line["zone"] != "body"
                }
            )
        repeated = {key for key, count in occurrences.items() if count >= 3}
        for record in records:
            classify_lines(record, repeated, profile)
            if (
                record.get("text_source") != "ocr"
                and record.get("ocr_text", "").strip()
            ):
                record["text"] += (
                    "\n\n[画像からの文字認識・要確認]\n" + record["ocr_text"].strip()
                )
        # 5. 原文に戻れる出典を保ち、CSV・JSON・テキストに保存します。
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
        counts = Counter(w for record in records for w in set(record["warnings"]))
        summary = {
            "schema_version": SCHEMA_VERSION,
            "document_id": document_id,
            "source_file": source.name,
            "source_sha256": source_sha,
            "source_bytes": source.stat().st_size,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pdf_total_pages": total_pages,
            "selected_pages": [i + 1 for i in selected],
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
                "profile": profile,
                "tables": tables,
                "ocr": ocr_mode,
                "charts": charts,
                "vision_model": vision_model,
            },
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "verification": "Automatic candidates only; compare important passages with original PDF.",
        }
        summary["pages_with_processing_errors"] = [
            r["pdf_page"]
            for r in records
            if r["errors"] or (r.get("vision") or {}).get("status") == "error"
        ]
        write_json(run / "summary.json", summary)
        write_json(
            status_file,
            {
                "status": (
                    "completed_with_errors"
                    if summary["pages_with_processing_errors"]
                    else "completed"
                ),
                "processed_pages": len(records),
            },
        )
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




# ── 3　画像を読む範囲の選択と、1ページ分の結果の統合 ────────────────────────────────

OCR_RENDER_SCALE = 2.7  # 細かい文字を読むため、PDFを拡大して画像化。


def scale_bbox(box, sx, sy, offset=(0, 0)):
    """画像上の範囲を、倍率と開始位置を使ってPDF上の範囲に変換します。
    boxは[左, 上, 右, 下]、sx・syは横・縦の倍率、offsetは切り出し元の位置です。"""
    return [
        round(box[0] * sx + offset[0], 2),
        round(box[1] * sy + offset[1], 2),
        round(box[2] * sx + offset[0], 2),
        round(box[3] * sy + offset[1], 2),
    ]


def enrich_page(
    source,
    page,
    record,
    run,
    ocr_mode,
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
    regions = select_ocr_regions(page, record, ocr_mode)
    if ocr_mode == "tables" and not tables_enabled:
        regions = []
    image = None
    record["ocr_mode"] = ocr_mode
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
                crop = image.crop((x0, y0, max(x0+1,x1), max(y0+1,y1)))
                filename = f'p{record["pdf_page"]:04d}_ocr{index+1:02d}.png'
                target = run / "images" / filename
                try:
                    if ocr_mode == "tables" and not image_grid(crop):
                        continue
                    crop.save(target)
                    prepared = prepare_ocr_image(crop)
                    prepared_path = target.with_name(target.stem + "_prepared.png")
                    try:
                        prepared.save(prepared_path)
                    finally:
                        prepared.close()
                    result = read_image(prepared_path, ocr_config)
                    result["ocr_input"] = "images/" + prepared_path.name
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
                    # 罫線の検出は画像の座標で行い、保存時にPDFの座標へ戻します。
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
                    for table in (
                        extract_image_tables(crop, pixel_words)
                        if tables_enabled
                        else []
                    ):
                        table["bbox"] = scale_bbox(
                            table["bbox"], sx, sy, (box[0], box[1])
                        )
                        if not any(
                            sum(abs(a - b) for a, b in zip(table["bbox"], t["bbox"]))
                            < 25
                            for t in record["table_candidates"]
                        ):
                            record["table_candidates"].append(table)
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


def select_ocr_regions(page, record, ocr_mode):
    """自動ではページ内の全画像を対象にする。本文の量や画像の面積で切らない。"""
    whole_page = [0, 0, page.width, page.height]
    if ocr_mode == "off":
        return []
    if ocr_mode == "always":
        return [whole_page]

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

    if not regions and ocr_mode == "auto" and not record["raw_text"].strip():
        # 文字の輪郭が図形になったPDFなど、直接取り出せる文字も画像もない場合。
        return [whole_page]
    return regions


def overlaps(a, b):
    """同じ文字列が別の行にある場合は残す。面積が半分以上重なる場合だけ照合。"""
    width = max(0, min(a[2],b[2]) - max(a[0],b[0]))
    height = max(0, min(a[3],b[3]) - max(a[1],b[1]))
    smaller = min((box[2]-box[0])*(box[3]-box[1]) for box in (a,b))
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
        if any(ocr_line_key(prev["text"]) == text and overlaps(prev["bbox"],line["bbox"])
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
        line["line_id"] = f'p{record["pdf_page"]:04d}-ocr{i+1:04d}'
    return lines


# ── 4　表とグラフのCSV保存 ────────────────────────────────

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
                            ],
                        )
                    )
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


# ── 5　コマンドで操作するときの入口 ────────────────────────────────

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
    parser.add_argument("--ocr", choices=["auto", "always", "off", "tables"], default="auto")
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
            ocr_mode=args.ocr,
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
