"""⑤の回帰テスト。白書の読み取り結果と模擬応答を使うのでOllamaなしでも実行できます。"""
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import answers
import chunks

DATA = Path(os.getenv("WHITEPAPER_DIR", ROOT / "output" / "whitepaper"))


class AnswerTest(unittest.TestCase):
    def setUp(self):
        available = {"available": True, "models": ["test"]}
        self.models = self.enter_mock("local_models", return_value=available)
        self.chat = self.enter_mock("generate", return_value=[])

    def enter_mock(self, name, **kwargs):
        mock = patch.object(answers, name, **kwargs)
        self.addCleanup(mock.stop)
        return mock.start()

    @property
    def index(self):
        """白書を使うテストだけ、手元で読み取ったデータを開きます。"""
        if not (DATA / "pages.json").is_file():
            self.skipTest("白書の読み取り結果が必要です")
        if not hasattr(type(self), "_index"):
            type(self)._index = chunks.KeywordIndex(json.loads(
                (DATA / "pages.json").read_text(encoding="utf-8")))
        return type(self)._index

    def ask(self, question, model="test"):
        result = chunks.answer_question(self.index, "C", question, model)
        for fact in result["citations"]:
            original = result["items"][fact["source"] - 1]
            self.assertIn(fact["quote"], original["text"])
            self.assertEqual(original["pdf_page"], fact["pdf_page"])
        return result

    def test_conversation_without_whitepaper(self):
        """架空の2年分を使い、年の入力から出典の確認までを試す。"""
        rows = []
        for year in (2017, 2018):
            for start in (1, 4, 7, 10):
                rows.append({
                    "kind": "グラフ", "pdf_page": 8, "printed_page": "5",
                    "title": f"実質GDP成長率（前期比） ／ {year}年{start}〜{start+2}月期",
                    "text": "GDP　約-2.5％", "value_type": "概算",
                })

        class Index:
            chunks = {"C": rows}

        def retrieve(index, method, question):
            periods = answers.gdp_periods(rows, question)
            matches = [c for c in rows if c["title"].split(" ／ ")[1] in periods]
            return matches[:5], {"mode": "rank"}

        def send(message, previous=""):
            q = answers.continue_question(previous, message)
            return answers.respond(Index(), "C", q, answers.DIRECT, retrieve)

        first = send("GDPの成長率を教えて")
        self.assertFalse(first["suggestions"])
        self.assertIn("2017年〜2018年", first["notice"])
        second = send("2017年", first["followup"])
        self.assertEqual(len(second["suggestions"]), 4)
        third = send("第2四半期", second["followup"])
        self.assertIn("2017年4〜6月期", third["answer"])
        self.assertIn("約-2.5％", third["answer"])
        self.assertEqual(third["citations"][0]["pdf_page"], 8)
        self.chat.assert_not_called()

    def test_ambiguous_question_and_quarters(self):
        result = self.ask("GDPの成長率を教えて")
        self.assertEqual(result["mode"], "clarify")
        self.assertFalse(result["answer"])
        self.assertFalse(result["suggestions"])
        self.assertIn("2015年〜2023年", result["notice"])
        year = answers.continue_question(result["followup"], "2020年")
        choices = self.ask(year)["suggestions"]
        self.assertEqual(len(choices), 4)
        for label in choices:
            self.assertIn("2020年", label)
            self.assertEqual(self.ask(answers.continue_question(year, label))["mode"], "graph")
        self.chat.assert_not_called()

    def test_period_conversation(self):
        topic = "GDPの成長率を教えて"
        year = answers.continue_question(topic, "２０２０年でお願いします")
        for period in ("4〜6月期", "4月から6月", "第2四半期", "Q2"):
            q = answers.continue_question(year, period)
            self.assertEqual(q, "2020年4〜6月期の" + topic)
        earlier = answers.continue_question(q, "2015年は？")
        self.assertEqual(earlier, "2015年の" + topic)
        self.assertEqual(answers.continue_question(earlier, "33ページを要約して"), "33ページを要約して")
        self.assertEqual(answers.continue_question("", "2020年"), "2020年")
        self.assertEqual(answers.continue_question("4〜6月期の" + topic, "2020"), q)

    def test_unknown_year(self):
        self.assertIn("2015年〜2023年", self.ask("2025年のGDPの成長率を教えて")["notice"])
        self.chat.assert_not_called()

    def test_fewer_choices_and_gaps(self):
        self.assertEqual(answers.year_range(["2015", "2017", "2018"]), "2015年、2017年〜2018年")

    def test_people_year(self):
        r = self.ask("女性研究者数は何人ですか？", answers.DIRECT)
        self.assertEqual(r["mode"], "clarify")
        self.assertFalse(r["suggestions"])
        self.assertIn("2013年〜2023年", r["notice"])
        graph = self.ask(answers.continue_question(r["followup"], "2023年"), answers.DIRECT)
        self.assertIn("183,300人", graph["answer"])
        self.chat.assert_not_called()

    def test_gdp_estimate(self):
        result = self.ask("日本の実質GDP成長率は2020年4〜6月期に前期比で何％でしたか？")
        self.assertIn("概算", result["answer"])
        self.assertIn("-7.8％", result["answer"])
        self.assertEqual(result["citations"][0]["pdf_page"], 15)
        self.chat.assert_not_called()

    def test_wrong_country_or_period(self):
        for q in ["2020年の日本のGDP成長率は年間で何％？", "米国のGDP成長率は2020年4〜6月期に何％でしたか？"]:
            self.assertFalse(self.ask(q)["answer"])
        self.chat.assert_not_called()

    def test_count_and_ratio(self):
        r = self.ask("2023年の日本の女性研究者数と割合を教えて")
        self.assertEqual([f["pdf_page"] for f in r["citations"]], [162, 162])
        self.assertIn("183,300人", r["answer"])
        self.assertIn("18.3％", r["answer"])
        self.chat.assert_not_called()

    def test_search_without_model_and_lists(self):
        self.assertEqual(self.ask("GDPの成長率を教えて", "")["mode"], "search")
        self.assertEqual(len(self.ask("コラム一覧")["items"]), 55)
        self.assertFalse(self.ask("999ページの世界経済を説明して")["answer"])
        self.assertEqual(self.ask("33ページから40ページを要約して")["mode"], "clarify")
        self.models.assert_not_called()

    def test_page_summary(self):
        for q in ("33ページを要約して", "紙面20ページのコラムを要約して"):
            r = self.ask(q)
            self.assertTrue(r["items"])
            self.assertEqual({c["pdf_page"] for c in r["items"]}, {33})
            self.assertTrue(all(c["kind"] == "本文" for c in r["items"]))
        self.assertEqual(self.chat.call_count, 2)
        self.assertEqual(self.ask("33ページ")["search"]["mode"], "page")
        self.assertEqual(self.chat.call_count, 2)

    def test_multiple_pages(self):
        def reply(model, question, excerpts, multiple):
            self.assertTrue(multiple)
            return [{"id": n, "answer": s["quote"]} for n, s in enumerate(excerpts[:2], 1)]
        self.chat.side_effect = reply
        r = self.ask("33ページと34ページの世界経済を要約して")
        self.assertEqual({f["pdf_page"] for f in r["citations"]}, {33, 34})
        self.assertEqual(r["mode"], "ai")

    def test_partial_and_missing(self):
        def one_page(model, question, excerpts, multiple):
            return [{"id": 1, "answer": excerpts[0]["quote"]}]
        self.chat.side_effect = one_page
        r = self.ask("33ページと34ページの世界経済を要約して")
        self.assertIn("一部", r["notice"])
        self.assertEqual(len(r["citations"]), 1)
        self.assertFalse(self.ask("33ページと999ページの世界経済を要約して")["answer"])
        self.assertEqual(self.chat.call_count, 1)

    def test_table_row_and_column(self):
        q = "PDF36ページの2023年の世界競争力ランキングで日本の総合順位は何位ですか？"
        self.chat.return_value = [{"id": 1, "answer": "35位"}]
        r = self.ask(q)
        self.assertEqual(r["answer"], "35位")
        self.assertIn("日本", r["quote"])
        self.assertIn("総合順位", r["quote"])
        self.chat.return_value = [{"id": 1, "answer": "26位"}]
        self.assertFalse(self.ask(q)["answer"])

    def test_invalid_sources_and_units(self):
        chunk = {"pdf_page": 4, "title": "集計", "kind": "本文", "text": "2023年の成長率は−3.1％です。"}
        excerpts = answers.prepare([chunk], "2023年の成長率は？")
        def check(n, text):
            return answers.checked({"id": n, "answer": text}, excerpts, [chunk], "2023年の成長率は？")
        self.assertTrue(check(1, "-3.1％"))
        for n in (0, -1, 2, True, "1"):
            self.assertIsNone(check(n, "-3.1％"))
        for answer in ("3.1％", "-3.1人", "-3.1％ポイント", "2022年は-3.1％", "-4.1％"):
            self.assertIsNone(check(1, answer))
        excerpts[0]["quote"] = "別の引用 -3.1％"
        self.assertIsNone(check(1, "-3.1％"))

    def test_average_and_no_evidence(self):
        q = "PDF33ページの2023年の世界経済成長率は何％でしたか？"
        for value in ("3.8％", "99％", ""):
            self.chat.return_value = [{"id": 1, "answer": value}] if value else []
            r = self.ask(q)
            self.assertEqual(r["mode"], "insufficient")
            self.assertFalse(r["citations"])
            self.assertTrue(r["items"])
        self.chat.return_value = [{"id": 1, "answer": "3.1％"}]
        self.assertEqual(self.ask(q)["answer"], "3.1％")

    def test_unverified_rows(self):
        for flag in ({"unit_review": True}, {"label_review": True}, {"value_type": "画像OCR・要確認"}):
            self.assertFalse(answers.usable({"kind": "表", **flag}))

    def test_errors_keep_sources(self):
        q = "33ページの世界経済を要約して"
        gpu = HTTPError("", 500, "", {}, io.BytesIO(b"Vulkan device lost"))
        for err, label in [(TimeoutError(), "180秒"), (gpu, "GPU"), (ValueError(), "形式")]:
            self.chat.side_effect = err
            r = self.ask(q)
            self.assertEqual(r["mode"], "error")
            self.assertIn(label, r["notice"])
            self.assertTrue(r["items"])
        self.models.return_value = {"available": False, "models": []}
        self.assertIn("接続", self.ask(q)["notice"])


if __name__ == "__main__":
    unittest.main()
