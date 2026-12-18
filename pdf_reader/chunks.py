"""PDFを検索しやすいまとまりに分け、質問の根拠を探す。

【全体の流れ】
    pdf_reader.py が読み取ったページ
      ↓ build で3通りの抜粋を作る
    A　500文字ずつ切る
    B　見出し・段落・文の終わりを手掛かりに分ける
    C　Bに加え、表の列名と値、グラフの項目名と値を一緒に残す
      ↓ KeywordIndex にまとめる
    キーワードで探す → find で指定語をすべて含む抜粋を探す
    質問文で探す     → retrieve で関連する抜粋を最大5件に絞る（一覧は全件）
      ↓ 文章生成モデルを選んだ場合だけ
    answers.py で各要点と引用を照合し、確認できた範囲を返す

【このコードで使う用語】
    チャンク    検索結果の1件にあたる抜粋。本文の段落、表の1行など。
    出典        元のPDF名やページ番号など、原文を見直すための情報。
    索引        抜粋と検索しやすい形に変換した文字列をまとめたもの。
    引用        AIが回答の根拠として示す、抜粋中の連続した原文。

【読み始める場所】
    第2章の build と answer_question が入口。
    「女性研究者は何人？」で割合を除く処理は第7章の matches_request を参照。
    質問の解釈と順位の統合は search.py で行う。回答生成にはPC内のOllamaを使う。
"""

import search
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


# ============================================================
# 1. 分割と検索の基本設定
# ============================================================


METHODS = ("A", "B", "C")
LIMIT = 500  # 方式Aの文字数。方式B・Cでは本文やグラフの行を区切る目安。
MIN_MATCH_RATIO = 0.3  # 質問から作った検索語のうち、最低3割の一致を求める

# 白書の検索で使った重み。見出しの一致、人数の単位、指定列を優先する。
TITLE_WEIGHT = 1.35
DETAIL_WEIGHT = 1.3
LABEL_ONLY_WEIGHT = 0.5
LENGTH_SCALE = 900  # 種類の異なる語を多く含む長い抜粋の得点を補正する目安


# ============================================================
# 2. 資料の登録と質問への回答
# ============================================================


def build(records):
    """1冊の各ページをA・B・Cの3方式で分割する。

    例　96ページで会社名を紹介し、97ページで「同社」と続く場合、
    97ページの本文に会社名を添え、見出しの出典は96ページとして別に残す。
    """
    result = {mode:[] for mode in METHODS}
    previous = None
    for page in records:
        context = continuation(previous, page)
        for mode in METHODS:
            for chunk in split_page(page, mode):
                if context and chunk["kind"] == "本文" and not chunk["title"]:
                    name, line_id, intro = context
                    if intro.intersection(chunk.get("line_ids", [])):
                        chunk.update(title=name, context_page=previous["pdf_page"],
                                     context_line_id=line_id)
                result[mode].append(chunk)
        previous = page
    return result


def answer_question(index, method, question, model):
    """検索結果と回答生成をつなぐ。モデル未選択時は検索だけを行う。"""
    from answers import respond
    return respond(index, method, question, model, retrieve)


# ============================================================
# 3. ページを分けて、元の資料に戻れる番号を付ける
# ============================================================


def split_page(page: dict, method: str):
    """ページの分割方法を選び、各抜粋に出典を付ける。"""
    lines = visible(page)
    if method == "A":
        text = page.get("text", "")
        blocks = [
            {"kind": "固定長", "title": "", "text": text[i:i + LIMIT], "start": i}
            for i in range(0, len(text), LIMIT)
        ]
    else:
        blocks = group_by_layout(page, lines, method)

    # 例　C-p0215-003 は方式Cで作ったPDF 215ページの3番目のまとまり。
    for number, block in enumerate(blocks, 1):
        if not block["text"].strip():
            continue
        page_num = page["pdf_page"]
        yield {
            "chunk_id": f"{method}-p{page_num:04d}-{number:03d}",
            "method": method,
            "document_id": page.get("document_id"),
            "source_file": page.get("source_file"),
            "pdf_page": page_num,
            "printed_page": page.get("printed_page"),
            "text_source": page.get("text_source", "pdf_text"),
            "warnings": page.get("warnings", []),
            "verified": False,
            **block,
        }


def group_by_layout(page, lines, method):
    """方式Cでは図表を先に整理し、本文と重ならないように元の順番へ戻す。"""
    objects, excluded = structured(page, lines) if method == "C" else ([], set())
    grouped = []
    for block in body_chunks(page, lines, excluded):
        # 単独の目盛りは省く。図表の中で項目と組にした数値は残す。
        if block["kind"] in ("本文", "画像の文字") and numeric_fragment(block["text"]):
            continue
        if (
            grouped and grouped[-1]["kind"] == "見出し"
            and block["title"] and grouped[-1]["text"] in block["title"]
        ):
            heading = grouped.pop()
            block["line_ids"] = heading["line_ids"] + block["line_ids"]
        grouped.append(block)

    order = {line["line_id"]: line["bbox"][1] for line in lines}

    def position(block):
        """本文は先頭行、図表は外枠の上端を使って紙面の上から並べる。"""
        if block.get("line_ids"):
            return order[block["line_ids"][0]]
        return block.get("bbox", [0, float("inf")])[1]

    return sorted(grouped + objects, key=position)


def normalize(text):
    """検索時だけ、全角・半角、英字の大小、PDFの改行や空白の違いを吸収。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", "", text).replace("−", "-").replace("〜", "~")


def sentence_blocks(text):
    """長い段落は句点を優先。句点のない長文でも必ず先に進みます。"""
    while len(text) > LIMIT:
        end = max(text.rfind(mark, 0, LIMIT) for mark in "。！？\n") + 1
        end = end or LIMIT
        yield text[:end]
        text = text[end:]
    if text:
        yield text


def visible(page):
    """余白を除き、出典の折り返し（字下げされた続き）を前の行に戻します。"""
    result = []
    for line in page.get("lines", []):
        if line.get("excluded_reason") or not line["text"].strip():
            continue
        if result and result[-1]["role"] == "note_candidate" and line["role"] == "text":
            prev = result[-1]
            size = prev.get("font_size", 10)
            if (line["bbox"][0] - prev["bbox"][0] >= 2 * size
                    and 0 < line["bbox"][1] - prev["bbox"][3] < size
                    and abs(line.get("font_size", 10) - size) < .5):
                prev["text"] += line["text"]
                prev["line_ids"].append(line["line_id"])
                prev["bbox"][3] = line["bbox"][3]
                continue
        result.append({**line, "bbox": list(line["bbox"]), "line_ids": [line["line_id"]]})
    return result


def numeric_fragment(text):
    """目盛りや目次の数字だけの断片。原文と図表の項目・数値の組は残す。"""
    value = normalize(text)
    return bool(value and re.fullmatch(r"[\d.,+%()\-・、〈〉:<>~]+", value))


# ============================================================
# 4. 本文の改行や改ページを整理する
# ============================================================


def body_chunks(page, lines, excluded):
    """印刷時の折り返しをつなぎ、見出し・段落・図の境界で区切ります。"""
    heading = ""
    group = []
    previous = None

    def flush():
        """ここまでの行を本文としてまとめ、次の段落に備えて空にする。"""
        if not group:
            return
        joined = "".join(group)
        for piece in sentence_blocks(joined):
            if piece.strip():
                yield {"kind": "本文", "title": heading, "text": piece.strip(),
                       "line_ids": list(ids)}
        group.clear()
        ids.clear()

    ids = []
    for line in lines:
        role, text = line.get("role"), line["text"].strip()
        if line["line_id"] in excluded:
            yield from flush()
            previous = None
            continue
        if role == "heading_candidate" and numeric_fragment(text):
            yield from flush()
            previous = None
            continue
        if role == "heading_candidate":
            yield from flush()
            heading = (heading + " " + text).strip() if previous and previous.get("role") == role else text
            previous = line
            # 見出しそのものも保存し、見出しだけのページで失われないようにします。
            yield {"kind": "見出し", "title": "", "text": text, "line_ids": [line["line_id"]]}
            continue
        if role in ("figure_caption", "table_caption", "note_candidate"):
            yield from flush()
            yield {"kind": "注記" if role == "note_candidate" else "図表題",
                   "title": heading, "text": text, "line_ids": line["line_ids"]}
            previous = None
            continue
        if previous and group:
            gap = line["bbox"][1] - previous["bbox"][3]
            if (group[-1].endswith(("。", "！", "？", "。」")) or gap > line.get("font_size", 10) * 1.4):
                yield from flush()
            elif line.get("parallel_segments") or previous.get("parallel_segments"):
                group.append("\n")
            elif re.search(r"[a-zA-Z]$", group[-1]) and re.match("[a-zA-Z]", text):
                group.append(" ")
        group.append(text)
        ids.append(line["line_id"])
        previous = line
    yield from flush()
    if not lines and page.get("text", "").strip():
        for piece in sentence_blocks(page["text"]):
            yield {"kind": "本文", "text": piece, "title": ""}
    elif page.get("text_source") != "ocr" and page.get("ocr_text", "").strip():
        for piece in sentence_blocks(page["ocr_text"]):
            yield {"kind": "画像の文字", "title": "OCR・要確認", "text": piece}


def continuation(previous, page):
    """直前のページと続いている根拠があるときだけ、見出しを借ります。"""
    if not previous or previous["pdf_page"] + 1 != page["pdf_page"]:
        return
    if any(previous.get(k) != page.get(k) for k in ("document_id", "source_file")):
        return
    before = visible(previous)
    headings = [line for line in before if line["role"] == "heading_candidate"]
    if not headings or before[-1]["role"] != "text":
        return
    heading = headings[-1]
    name = heading["text"].strip()
    if not name or len(name) > 90 or numeric_fragment(name) or name == "コラム":
        return
    intro = []
    for line in visible(page):
        if line["role"] != "text" or line["text"].startswith(("写真：", "写真:")):
            break
        intro.append(line)
    if not intro:
        return
    start = "".join(l["text"] for l in intro)
    company = r"(?:株式会社|有限会社|合同会社|[（(][株有][）)]|㈱)"
    if re.search(company, name):
        if (("同社" not in start and not before[-1]["text"].endswith("、"))
                or re.search(company, start)):
            return
    elif (before[-1]["text"].rstrip().endswith(("。", "！", "？", "」"))
          or not re.search(r"[ぁ-んァ-ヶ一-龯]", before[-1]["text"])
          or not re.match(r"[ぁ-んァ-ヶ一-龯]", start)):
        return
    # 複数行に分かれた見出しも、途中の行から始まらないように戻す。
    if not re.search(company, name):
        # 横に所属や氏名が並ぶときは見出し同士の座標を比較する。
        for line in reversed(headings[:-1]):
            height = heading["bbox"][3] - heading["bbox"][1]
            gap = heading["bbox"][1] - line["bbox"][3]
            if (line["text"].strip() == "コラム" or len(line["text"] + name) > 110
                    or not - 1 <= gap <= height * .6
                    or abs(line["bbox"][0] - heading["bbox"][0]) > height * 1.5):
                break
            name = line["text"].strip() + name
            heading = line
    return name, heading["line_id"], {l["line_id"] for l in intro}


# ============================================================
# 5. 表やグラフを、項目と値が分かる形で残す
# ============================================================


def inside(line, box):
    """文字列の中心が表やグラフの枠内にあるかを調べる。"""
    x, y, right, bottom = line["bbox"]
    return box[0] <= (x + right) / 2 <= box[2] and box[1] <= (y + bottom) / 2 <= box[3]


def caption(lines, box):
    """図表の上にある題名のうち、直前のものを選ぶ。"""
    above = [x for x in lines if x["role"] in ("table_caption", "figure_caption")
             and 0 <= box[1] - x["bbox"][3] <= 150]
    return above[-1] if above else None


def notes(lines, box):
    """直下の注記を添えます。別の図や本文が始まったら終了します。"""
    found = []
    for line in lines:
        if line["bbox"][1] < box[3] - 1:
            continue
        if line["bbox"][1] > box[3] + 84:
            break
        if line["role"] == "note_candidate":
            found.append(line["text"])
        elif found or line["role"] in ("table_caption", "figure_caption", "heading_candidate"):
            break
    return found


def structured(page, lines):
    """表の列や系列が混ざらないように、復元できた範囲だけ本文から分けます。"""
    excluded = set()
    blocks = []
    charts = page.get("charts", [])
    for index, chart in enumerate(charts, 1):
        blocks.extend(chart_chunks(chart, index, lines))
        if chart.get("keep_original"):
            continue
        # 均等目盛りの複合図は枠の外にも軸の数字や凡例があります。
        x, y, right, bottom = chart["bbox"]
        legend = {chart.get("series"), *chart.get("sample_size_text", [])}
        legend.update(item.get("series") for item in chart["items"])
        for line in lines:
            text = line["text"].strip()
            nearby = [x - 34, y - 50, right + 34, bottom + 42]
            axis = re.fullmatch(r"[0-9０-９.．%％（）()－−年 :：前期比]+", text)
            if inside(line, chart["bbox"]) or (inside(line, nearby) and (text in legend or axis)):
                excluded.add(line["line_id"])

    for index, table in enumerate(page.get("table_candidates", []), 1):
        box, rows = table["bbox"], table["rows"]
        cap = caption(lines, box)
        # グラフの目盛りや飾り枠も表候補になるので、二重登録を防ぎます。
        if (any(inside(table, c["bbox"]) for c in charts)
                or (cap and cap["role"] == "figure_caption") or len(rows) < 2):
            continue
        image_table = table.get("method") == "image_grid_and_ocr"
        header = table.get("column_names") or rows[0]
        if not header or not any(v and re.search(r"[a-zA-Zぁ-んァ-ヶ一-龯]", str(v)) for v in header):
            continue
        # 企業紹介の飾り枠を列見出しと誤認しないよう、無題の枠は厳しく判定。
        if not cap and not image_table and (len(rows) < 3 or any(len(str(v or "")) > 36 or "\n" in str(v) for v in header)):
            continue
        if not any(sum(bool(v) for v in row) >= 2 for row in rows[1:]):
            continue
        title = cap["text"] if cap else f"表候補 {index}"
        # 表の右上に単位だけが印字されていれば、表の見出しと一緒に残す。
        units = [l["text"].strip() for l in lines
                 if -1 <= box[1] - l["bbox"][3] <= 12
                 and box[0] <= l["bbox"][0] <= box[2] + 5
                 and re.fullmatch(r"[（(](?:[％%]|[百千万億兆]*[人円件社])[）)]", l["text"].strip())]
        if len(units) == 1 and units[0] not in title:
            title += " " + units[0]
        if image_table:
            title += "（画像OCR・原文要確認）"
        footnotes = notes(lines, box)
        # 空欄を飛ばさず、見出しが欠けた列は列番号を使います。
        for number, row in enumerate(rows[1:], 2):
            blocks.append({
                "kind": "表",
                "title": title,
                "text": format_table_row(header, row),
                "table_index": index,
                "row_number": number,
                "bbox": box,
                "notes": footnotes,
                "value_type": "画像OCR・要確認" if image_table else "表候補",
            })
        excluded.update(l["line_id"] for l in lines if inside(l, box))
    return blocks, excluded


def format_table_row(header, row) -> str:
    """空欄があっても列を詰めず、見出しと値を同じ列番号で取り出す。

    例　2023年が空欄で2024年が350万円なら、350万円は2024年に残る。
    """
    pairs = []
    for column in range(max(len(header), len(row))):
        key = header[column] if column < len(header) else None
        value = row[column] if column < len(row) else None
        label = key or f"{column + 1}列目"
        display = value if value not in (None, "") else "［空欄・未読］"
        pairs.append(f"{label}　{display}")
    return "\n".join(pairs)


def chart_chunks(chart, index, lines):
    """複合図は四半期別、通常の棒は系列別。数値の由来と単位を明記します。"""
    box = chart["bbox"]
    title = chart.get("title") or f"グラフ候補 {index}"
    base = {"kind": "グラフ", "bbox": box, "chart_index": index, "notes": notes(lines, box)}
    # 比較する項目を同じ時点・同じ行ごとにまとめる。印字のない値だけに「約」を付ける。
    if chart["chart_type"] in ("multi_line", "quarterly_line_and_stack", "annual_stack",
                               "monthly_index", "grouped_percent"):
        if chart.get("unit_review"):
            base["unit_review"] = True
        groups = defaultdict(list)
        for item in chart["items"]:
            groups[item["label"]].append(item)
        for label, items in groups.items():
            rows = []
            kinds = set()
            for item in items:
                if item.get("printed_value") is not None:
                    value = str(item["printed_value"]) + (item.get("unit") or "（単位要確認）")
                    kinds.add("印字値")
                elif item.get("estimated_value") is not None:
                    suffix = "" if item["unit"] == "指数" else item["unit"]
                    value = f"約{item['estimated_value']:.1f}{suffix}"
                    kinds.add("概算")
                else:
                    value = "未読"
                rows.append(f"{item['series']}　{value}")
            kind = "印字値・概算" if len(kinds) > 1 else next(iter(kinds), "未読")
            if kind == "概算":
                rows.insert(0, "図形から求めた概算値（要確認）")
            elif kind == "印字値・概算":
                rows.insert(0, "「約」は図形から計算した概算値（要確認）")
            yield {**base, "title": f"{title} ／ {label}", "value_type": kind, "text": "\n".join(rows)}
        return
    labels = [title, chart.get("series"), *chart.get("sample_size_text", [])]
    title = " ／ ".join(t for t in labels if t)
    # 金額と割合を一緒に残すと、円グラフを「何兆円」「何％」の両方で探せる。
    if chart["chart_type"] == "donut" and (chart.get("amount_unit") or chart.get("total")):
        rows = []
        total = chart.get("total")
        if total:
            rows.append(f'{total["label"]}　{total["value"]}{total["unit"]}')
        for item in chart["items"]:
            amount = item.get("amount_printed")
            money = f'{amount}{chart["amount_unit"]}　' if amount else ""
            rows.append(f'{item["label"]}　{money}{item["printed_value"]}')
        yield {**base, "title": title, "value_type": "印字値", "text": "\n".join(rows)}
        return

    # 旧データでは「百人」が系列名に入り、「％」だけが単位欄に残る場合がある。
    # 軸の区別がつかなければ数値を残し、単位を推測せず自動回答から外す。
    possible = {u for t in [chart.get("series"), *chart.get("unit_text", [])]
                for u in re.findall(r"[（(]([百千万億兆]*[人社円件倍年]|[%％])[）)]", t or "")}
    fallback = next(iter(possible)) if len(possible) == 1 and not chart.get("unit_review") else None
    rows = []
    for item in chart["items"]:
        value = item.get("printed_value")
        unit = item.get("unit", fallback)
        display = str(value) if value is not None else "未読"
        if value is not None:
            if "%" in normalize(display):
                unit = "％"
            elif unit in ("百人", "千人", "万人") and re.fullmatch(r"\d{1,3}(?:,\d{3})*|\d+", display):
                # 白書162ページの「1,833百人」は183,300人。元の表記も残す。
                scale = {"百人": 100, "千人": 1000, "万人": 10000}[unit]
                people = int(display.replace(",", "")) * scale
                display = f"{people:,}人（印字 {display}、単位 {unit}）"
            elif unit:
                display += unit
            else:
                display += "（単位要確認）"
                base["unit_review"] = True
        label = item.get("label") or "項目未読"
        if (not item.get("label") or ("\n" in label and numeric_fragment(label))
                or (chart["chart_type"] == "horizontal_bar" and numeric_fragment(label))):
            base["label_review"] = True
        rows.append(f"{label}　{display}")
    batch = []
    for row in rows:
        if batch and len("\n".join(batch + [row])) > LIMIT:
            yield {**base, "title": title, "value_type": "印字値", "text": "\n".join(batch)}
            batch = []
        batch.append(row)
    if batch:
        yield {**base, "title": title, "value_type": "印字値", "text": "\n".join(batch)}


# ============================================================
# 6. 抜粋を保存し、キーワードで探す
# ============================================================


def json_lines(chunks):
    """1行に1件ずつ保存できる形式（JSONL）に変える。"""
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks).encode("utf-8")


def save_chunks(folder, records):
    """方式ごとのファイルを作り、保存した抜粋の件数を返す。"""
    results = build(records)
    for mode, chunks in results.items():
        (Path(folder) / f"chunks_{mode}.jsonl").write_bytes(json_lines(chunks))
    return {mode:len(items) for mode, items in results.items()}


class KeywordIndex:
    """PC内でキーワードを検索。空白区切りの全語を含む結果だけ返します。"""
    def __init__(self, records):
        """抜粋と、検索用に表記をそろえた見出し・本文・注記を用意する。"""
        self.chunks = build(records)
        self.features = {}
        self.search = search.Search(records)
        self.entries = {}
        for mode, chunks in self.chunks.items():
            self.entries[mode] = [(c, normalize(c["title"]), normalize(c["text"]),
                                   normalize(" ".join(c.get("notes", [])))) for c in chunks]

    def find(self, mode, query, page=None, limit=20, offset=0):
        """例　「技能検定 職種」で両方の語がある抜粋を探す。"""
        terms = list(dict.fromkeys(normalize(q) for q in query.split()))
        found = []
        for c, title, text, notes_text in self.entries[mode]:
            if page is not None and c["pdf_page"] != page:
                continue
            if not all(t in title or t in text or t in notes_text for t in terms):
                continue
            # 表題や本文を優先し、注記だけの一致は後に並べます。
            score = sum(4 * (t in title) + 3 * (t in text) + min(text.count(t), 3) for t in terms)
            found.append((score, c))
        if terms:
            found.sort(key=lambda item:-item[0])
        return {"total": len(found), "items": [c for _, c in found[offset:offset + limit]],
                "count": len(self.chunks[mode])}


# ============================================================
# 7. 質問の内容に合う根拠を選び、順位を付ける
# ============================================================


def terms(text):
    """「製造業」を「製造」「造業」に分ける。英数字はまとまりを保つ。"""
    text = normalize(text)
    result = set()
    for word in re.findall(r"[a-z0-9]+(?:[.-][0-9]+)*|[ぁ-んァ-ヶ一-龯々ー]+", text):
        if word[0].isascii():
            result.add(word)
        else:
            # 助詞だけの一致で関係の薄い箇所を選ばないようにします。
            result.update(word[i:i + 2] for i in range(len(word) - 1)
                          if re.search(r"[ァ-ヶ一-龯々]", word[i:i + 2]))
    return result


def wants_people(question):
    """『何人』『人数』を人数指定として扱う。割合も尋ねる質問は絞り込まない。"""
    return ("何人" in question or "人数" in question) and not re.search(r"割合|比率|何%", question)


def matches_request(question, chunk):
    """数値の質問で、指定年がない抜粋や単位の違う系列を根拠にしない。"""
    # 保持した改行や空白を残す。「2023　183,300人」を一続きの数字にしない。
    text = unicodedata.normalize("NFKC", chunk["title"] + "\n" + chunk["text"])
    years = re.findall(r"(?<!\d)((?:19|20)\d{2})年", question)
    for year in years:
        # 2022年度を「22年度」と省略した表にも対応。
        if (not re.search(r"(?<!\d)" + year + r"(?!\d)", text)
                and not (chunk["kind"] == "表" and re.search(r"(?<!\d)" + year[2:] + r"年度", text))):
            return False
    if re.search(r"いくら|何円", question) and not re.search(r"円|ドル|ユーロ|無料|無償|金額|料金|価格", text):
        return False
    if chunk["kind"] == "グラフ":
        body = normalize(chunk["text"])
        if wants_people(question) and "%" in body and not re.search(r"\d[百千万億]*人", body):
            return False
        if "何%" in question and "%" not in body and re.search(r"\d[百千万億]*人", body):
            return False
    return True


def candidate_terms(index, method):
    """見出しと本文の検索語を方式ごとに一度だけ作り、次の質問でも使う。"""
    if method not in index.features:
        index.features[method] = [
            (terms(chunk["title"]), terms(chunk["text"]), chunk)
            for chunk in index.chunks[method]
            if not chunk.get("unit_review") and not chunk.get("label_review")
        ]
    return index.features[method]


def retrieve(index, method, question):
    # 2件同時に質問されても、同じ資料の索引を二重に作らない。
    with index.search.lock:
        return index.search.find(index, method, question, document_scores, matches_request)


def evidence(index, method, question):
    return retrieve(index, method, question)[0]


def document_scores(index, method, question):
    """質問と抜粋の共通点を調べ、条件に合う候補を得点順に返す。"""
    question = normalize(question)
    keys = terms(question)
    if not keys:
        return {}

    # 1. いくつの抜粋に同じ語が登場するかを数える。
    entries = candidate_terms(index, method)
    counts = defaultdict(int)
    hits = []
    for title, body, chunk in entries:
        matched = (keys & title) | (keys & body)
        for word in matched:
            counts[word] += 1
        if matched:
            hits.append((matched, title, body, chunk))

    # 2. 多くのページに出てくる一般的な語より、珍しい語の一致を重く見る。
    weights = {
        word: math.log(1 + (len(entries) + 1) / (counts[word] + 1))
        for word in keys
    }
    required = max(1, math.ceil(MIN_MATCH_RATIO * len(keys)))

    # 3. 方式Cでは、年・金額・人数などの条件も照合してから順位を付ける。
    scored = {}
    for matched, title, body, chunk in hits:
        if len(matched) < required:
            continue
        if method == "C" and not matches_request(question, chunk):
            continue
        score = score_match(method, question, chunk, matched, weights, title, body)
        scored[chunk["chunk_id"]] = score

    return scored


def score_match(method, question, chunk, matched, weights, title, body):
    """同じ語が見つかった場合に、何を優先するかを決める。"""
    score = sum(
        weights[word] * (TITLE_WEIGHT if word in title else 1)
        for word in sorted(matched)
    )
    if method == "C" and chunk["kind"] in ("グラフ", "表"):
        if wants_people(question) and re.search(r"\d[百千万億]*人", normalize(chunk["text"])):
            score *= DETAIL_WEIGHT

        # 同じ図に「全体」「参加したい企業」など複数の列がある場合。
        if chunk["kind"] == "グラフ":
            labels = chunk["title"].split(" ／ ")
            if len(labels) > 1 and normalize(labels[1]) in question:
                score *= DETAIL_WEIGHT

        # 図番号や金額の単位を明示した質問では、それが一致する図表を優先する。
        figure = re.search(r"図\d+[-ー]\d+", question)
        if figure and figure[0] in normalize(chunk["title"]):
            score *= DETAIL_WEIGHT
        amount_unit = re.search(r"(?:兆|億|万|千)円", question)
        if amount_unit and amount_unit[0] in normalize(chunk["text"]):
            score *= DETAIL_WEIGHT

    if chunk["kind"] in ("見出し", "注記", "図表題"):
        score *= LABEL_ONLY_WEIGHT
    return score / (1 + len(body) / LENGTH_SCALE)
