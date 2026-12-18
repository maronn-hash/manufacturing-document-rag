"""質問を解釈し、見出し一覧・文字検索・意味検索を使い分けます。

同じ資料を開いている間だけ、読みや意味検索用の索引を再利用します。
資料を切り替えると、前の索引は新しい質問には使われません。
"""
from collections import Counter
import json
import math
from pathlib import Path
import re
from threading import Lock
import unicodedata

import semantic

TOP_K = 5
PER_PAGE = 2
POOL = 20
MIN_SIMILARITY = 0.55
PAGE = re.compile(r"(紙面|pdf)?(?:の)?第?(\d{1,6})(?:ページ|ぺージ|ぺーじ|頁)")
COLUMN_LIST = re.compile(
    r"(?:全ての|すべての|全|資料の|この資料の)?(?:コラム|こらむ)(?:の|を)?"
    r"(?:一覧|すべて|全て|全部|見出し|タイトル|リスト|は)?(?:の一覧)?"
)
# 質問の末尾だけを対象にし、「教える技術」など本文中の言葉は残します。
REQUEST = re.compile(r"(?:について|を|が|は|の)?(?:教えて|見せて|表示して|探して|知りたい|お願いします|を表示|を出して)(?:ください|下さい|ほしい|くれる|もらえますか)?[。?!]*$")


def clean(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s).casefold()).replace("−", "-").replace("〜", "~")


def parse(question):
    """『紙面20ページ』と『PDF 33ページ』は別の番号として扱います。"""
    text = clean(question).rstrip("。!?")
    page = PAGE.search(text)
    scope = None
    if page:
        field = "printed_page" if page[1] == "紙面" else "pdf_page"
        scope = (field, int(page[2]))
        text = (text[:page.start()] + text[page.end():].removeprefix("の")).strip()
    return REQUEST.sub("", text).rstrip("。!?"), scope


def directory(records):
    """『コラム』の本文中の言及や目次を除き、実際の見出しをページ順に集めます。"""
    result = []
    for page in records:
        headings = page.get("heading_candidates", [])
        for i, heading in enumerate(headings):
            label = heading["text"].strip()
            if not (heading.get("level") == "column" or clean(label) == "コラム"):
                continue
            bbox = heading.get("bbox")
            parts = []
            for other in headings[i+1:i+5]:
                if other.get("level") == "column" or not bbox or not other.get("bbox"):
                    break
                x, y, _, bottom = other["bbox"]
                if y - bbox[3] > 52:
                    break
                # 見出しの右に並ぶ住所や小さな注記を混ぜない。
                if abs(x-bbox[0]) < 24 and bottom-y >= (bbox[3]-bbox[1]) * 0.78:
                    parts.append(other["text"])
            title = label + ("　" + " ".join(parts) if parts else "")
            result.append(dict(kind="コラム", title=title, text="原文でコラムの内容を確認できます。",
                               pdf_page=page["pdf_page"], printed_page=page.get("printed_page"),
                               bbox=bbox, line_ids=[heading.get("line_id")]))
    return sorted(result, key=lambda x: x["pdf_page"])


def in_scope(chunk, scope):
    return not scope or str(chunk.get(scope[0])) == str(scope[1])


def dictionary():
    path = Path(__file__).with_name("synonyms.json")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("groups"), list):
        raise ValueError
    for group in data["groups"]:
        if not isinstance(group, list) or not all(isinstance(s, str) and clean(s) for s in group):
            raise ValueError
    return data["groups"]


def related_queries(query, groups):
    """『国内総生産の構成比』→『GDPの構成比』と質問の残りを保つ。"""
    variants = {}
    for group in groups:
        for word in sorted(group, key=len, reverse=True):
            term = clean(word)
            pattern = re.escape(term)
            if term[0].isascii():
                pattern = r"(?<![a-z0-9])" + pattern
            if term[-1].isascii():
                pattern += r"(?![a-z0-9])"
            if re.search(pattern, query):
                for x in group:
                    if clean(x) not in query:
                        variants[x] = re.sub(pattern, lambda _: clean(x), query)
                break
    return variants


def grams(text):
    """専門用語の内部で2～4文字の並びを作ります。英数字は型番のまま残します。"""
    spans = re.findall(r"[a-z0-9]+(?:[.-][0-9]+)*|[ァ-ヶー一-龯々]{2,}", text)
    # ひらがなだけの質問・和語も検索できます。
    if not spans:
        spans = re.findall(r"[ぁ-んァ-ヶー一-龯々]+", text)
    for word in spans:
        if word.isascii() or len(word) == 1:
            yield word
        else:
            for n in (2, 3, 4):
                for i in range(len(word)-n+1):
                    yield word[i:i+n]


def bm25(texts, words):
    """資料内で珍しく、かつその抜粋でよく使われる語ほど重く評価します。"""
    scores = Counter()
    coverage = Counter()
    average = sum(map(len, texts)) / max(1, len(texts))
    for word, weight in words.items():
        hits = [(i, text.count(word)) for i, text in enumerate(texts) if word in text]
        idf = math.log((len(texts)+1) / (len(hits)+0.5))
        for i, count in hits:
            length = len(texts[i]) / max(average, 1)
            scores[i] += weight * idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * length))
            coverage[i] += weight
    total = sum(words.values()) or 1
    return {i: score * math.sqrt(coverage[i]/total) for i, score in scores.items()}


def positions(scores):
    return {i: pos for pos, i in enumerate(sorted(scores, key=scores.get, reverse=True), 1)}


def reciprocal(rank):
    """検索方法ごとの点数の尺度が違うため、順位に直して足します（RRF）。"""
    return 1 / (60 + rank) if rank else 0


class Search:
    def __init__(self, records):
        self.lock = Lock()
        self.columns = directory(records)
        self.encoder = None
        self.vectors = {}
        self.readings = {}
        self.converter = None
        self.warning = ""
        try:
            self.groups = dictionary()
        except (OSError, ValueError):
            self.groups = []
            self.warning = "synonyms.json を読めないため同義語を使っていません。"

    def read(self, text):
        if not self.converter:
            from pykakasi import kakasi
            self.converter = kakasi()
        return clean("".join(t["hira"] for t in self.converter.convert(text)))

    def dense(self, chunks, method, question, extra):
        """モデルがある場合だけ計算します。1回目は資料、2回目以降は質問のみです。"""
        if not self.encoder:
            self.encoder = semantic.Encoder()
        if method not in self.vectors:
            self.vectors[method] = self.encoder.encode([semantic.document_text(c) for c in chunks])
        queries = [question]
        if extra:
            queries.append(question + " " + " ".join(extra))
        return (self.vectors[method] @ self.encoder.encode(queries).T).max(axis=1)

    def find(self, index, method, question, prior, matches_request):
        """一覧は全見出しを返し、通常の質問だけを上位5件に絞ります。"""
        query, scope = parse(question)
        info = {"mode": "rank", "warning": self.warning, "semantic": False}
        if scope:
            info["scope"] = ("紙面" if scope[0] == "printed_page" else "PDF ") + str(scope[1]) + "ページ"
        if COLUMN_LIST.fullmatch(query):
            info["mode"] = "columns"
            return [c for c in self.columns if in_scope(c, scope)], info

        chunks = index.chunks[method]
        if not query and scope:
            info["mode"] = "page"
            return [c for c in chunks if in_scope(c, scope)], info
        if not query:
            return [], info
        valid = [i for i, c in enumerate(chunks) if in_scope(c, scope)
                 and not c.get("unit_review") and not c.get("label_review")
                 and (method != "C" or matches_request(query, c))]
        if not valid:
            return [], info

        variants = related_queries(query, self.groups)
        extra = list(variants)
        info["extra"] = extra
        words = dict.fromkeys(grams(query), 1.0)
        for term in extra:
            # 長い別名もひとつの語として採点し、字数による偏りを防ぐ。
            words.setdefault(clean(term), 0.65)
        if not words:
            return [], info
        entries = index.entries[method]
        texts = [t + "\n" + b for _, t, b, _ in entries]
        lexical = bm25(texts, words)
        kana_hits = set()
        # かなで入力された場合は漢字の読みも照合。通常の質問では変換コストを省く。
        if re.search("[ぁ-ん]{3,}", query) and not re.search("[一-龯]", query):
            try:
                if method not in self.readings:
                    self.readings[method] = [self.read(t) for t in texts]
                readings = self.readings[method]
                kana_query = self.read(query)
                for i, value in bm25(readings, dict.fromkeys(grams(kana_query), 1)).items():
                    if kana_query in readings[i]:
                        kana_hits.add(i)
                        lexical[i] = max(lexical.get(i, 0), value)
                info["kana"] = True
            except ImportError:
                info["warning"] += " 読み検索の部品がありません。"
        dense = {}
        if semantic.ready():
            try:
                similarity = self.dense(chunks, method, query, extra)
                dense = {i: float(similarity[i]) for i in valid}
                info["semantic"] = True
            except Exception as error:  # 推論エンジンの固有エラーも文字検索で補う
                info["warning"] += f" 意味検索を使えませんでした（{type(error).__name__}）。"
        # これまでの年・単位・系列名・見出しを考慮した評価も残します。
        original = prior(index, method, query)
        # 同義語の一部だけの一致は採用しない（例「デジタル」だけでDXとしない）。
        # 長い同義語ほど一致数が増える。元の語も見つかった場合は加点に上限を置く。
        ceiling = max((original.get(chunks[i]["chunk_id"], 0) for i in valid), default=0)
        for alias, variant in variants.items():
            phrase = clean(alias)
            eligible = {chunks[i]["chunk_id"] for i in valid if phrase in texts[i]}
            if not eligible:
                continue
            replacement = prior(index, method, variant)
            for key, value in replacement.items():
                if key in eligible:
                    if len(variant) > len(query) and ceiling:
                        value = min(value, ceiling * 0.85)
                    original[key] = max(original.get(key, 0), value * 0.92)
        return combine(entries, valid, query, extra, lexical, dense, original, kana_hits), info


def combine(entries, valid, query, extra, lexical, dense, original, kana_hits):
    """文字と意味の順位を統合。見出し・系列・単位の一致も反映します。"""
    lex = {i: lexical[i] for i in valid if i in lexical}
    lex_rank = positions(lex)
    vec_rank = positions(dense)
    best = max(lex.values(), default=0)
    base = {i: original[entries[i][0]["chunk_id"]] for i in valid
            if entries[i][0]["chunk_id"] in original}
    top = max(base.values(), default=0)
    keywords = [query] + [clean(t) for t in extra]
    scores = {}
    # 製品型番など英数字だけの問い合わせに、意味が似ただけの別製品を返さない。
    identifier = re.fullmatch(r"[a-z0-9._-]+", query)
    identifier_pattern = re.compile(r"(?<![a-z0-9])" + re.escape(query) + r"(?![a-z0-9])")
    specific = re.search(r"何円|いくら|(?:19|20)\d{2}年", query)
    for i in valid:
        chunk, title, body, _ = entries[i]
        l, d = lex_rank.get(i), vec_rank.get(i)
        exact = any(t in title or t in body for t in keywords)
        heading = any(t == title or (len(title) >= 3 and title in t) for t in keywords)
        if identifier and not (identifier_pattern.search(title) or identifier_pattern.search(body)
                               or any(t in title or t in body for t in keywords[1:])):
            continue
        if specific and i not in base and not exact:
            continue
        # 上位候補でも一致が弱ければ外し、無関係な資料で5件を埋めない。
        known = i in base or heading or exact or i in kana_hits
        by_word = l and l <= POOL and lex[i] >= best * 0.12 and not extra
        by_meaning = d and d <= POOL and dense[i] >= MIN_SIMILARITY
        if not (known or by_word or by_meaning):
            continue
        fusion = (0.6 * reciprocal(d) + 0.4 * reciprocal(l)) if dense else reciprocal(l)
        score = fusion + (0.024 * base.get(i, 0) / top if top else 0)
        # 見出し・単位を含めた従来の最良候補がBM25でも上位なら優先。
        if top and base.get(i) == top and l and l <= TOP_K:
            score += 0.007
        if i in kana_hits:
            score += 0.016
        if heading:
            score += 0.012
        elif exact:
            score += 0.004
        if chunk["kind"] in ("図表題", "見出し", "注記"):
            score *= 0.6
        scores[i] = score

    results, seen, per_page = [], set(), Counter()
    for i in sorted(scores, key=scores.get, reverse=True):
        chunk, title, body, _ = entries[i]
        page = chunk["pdf_page"]
        if per_page[page] >= PER_PAGE or (page, title, body) in seen:
            continue
        seen.add((page, title, body))
        per_page[page] += 1
        results.append({**chunk, "ranking": {"lexical": lex_rank.get(i), "semantic": vec_rank.get(i)}})
        if len(results) == TOP_K:
            break
    return results
