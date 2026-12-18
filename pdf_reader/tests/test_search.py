"""白書の読み取り結果を使う検索の回帰テスト。PDF原本・回答生成用のAIは不要です。"""
import csv
import json
import os
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chunks
import search
import semantic

DATA = Path(os.getenv("WHITEPAPER_DIR", ROOT / "output" / "whitepaper"))


class SearchTest(unittest.TestCase):
    @property
    def index(self):
        """白書を使うテストだけ、手元で読み取ったデータを開きます。"""
        if not (DATA / "pages.json").is_file():
            self.skipTest("白書の読み取り結果が必要です")
        if not hasattr(type(self), "_index"):
            type(self)._index = chunks.KeywordIndex(json.loads(
                (DATA / "pages.json").read_text(encoding="utf-8")))
        return type(self)._index

    def ask(self, question):
        return chunks.answer_question(self.index, "C", question, "")

    def test_columns_and_scope(self):
        for text in ["コラムを教えて", "コラム一覧", "コラムの一覧を教えてください"]:
            items = self.ask(text)["items"]
            self.assertEqual(len(items), 55)
            self.assertEqual(items[0]["pdf_page"], 33)
            self.assertIn("2023年の世界経済", items[0]["title"])
            self.assertEqual(len(set(x["pdf_page"] for x in items)), 55)
        for text in ["33ページのコラムを教えて", "紙面２０ページのコラム", "ＰＤＦ３３ぺージのコラム"]:
            self.assertEqual([x["pdf_page"] for x in self.ask(text)["items"]], [33])
        self.assertFalse(self.ask("999ページのコラム")["items"])
        self.assertFalse(self.ask("47ページのコラム")["items"])
        self.assertEqual(self.index.find("C", "コラム 世界経済")["total"], 2)

    @unittest.skipUnless((DATA / "verification.csv").is_file(), "比較用の正解データが必要です")
    def test_questions(self):
        with (DATA / "verification.csv").open(encoding="utf-8-sig") as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), 30)
        for case in cases:
            with self.subTest(number=case["No"]):
                result = self.ask(case["質問文"])
                items = result["items"]
                self.assertEqual(result["search"]["semantic"], semantic.ready())
                self.assertEqual(items[0]["chunk_id"], case["抜粋ID"])
                self.assertLessEqual(len(items), 5)
                self.assertLessEqual(max(Counter(x["pdf_page"] for x in items).values()), 2)
        for question in ["石川樹脂工業の2035年のロボット保有台数は何台ですか？",
                         "中村留精密工業の社員食堂のランチ料金はいくらですか？",
                         "2038年の日本の女性研究者数は何人ですか？"]:
            self.assertFalse(self.ask(question)["items"])

    def test_search_modes(self):
        self.assertEqual(self.ask("世界経済のコラムを教えて")["items"][0]["pdf_page"], 33)
        self.assertEqual(self.ask("国内総生産の構成比を教えて")["items"][0]["pdf_page"], 16)
        self.assertEqual(self.ask("33ページの世界経済の成長率は？")["items"][0]["pdf_page"], 33)
        self.assertIn("GDP", self.ask("国内総生産")["search"]["extra"])
        self.assertFalse(search.related_queries("train", self.index.search.groups))
        with patch("semantic.ready", return_value=True), patch.object(self.index.search, "dense", side_effect=RuntimeError):
            response = self.ask("世界経済のコラムを教えて")
            self.assertTrue(response["search"]["warning"])
            self.assertEqual(response["items"][0]["pdf_page"], 33)

    @unittest.skipUnless(semantic.ready(), "意味検索モデル追加後の確認")
    def test_meaning_only(self):
        index = chunks.KeywordIndex([{"pdf_page": 1, "text": "製造現場の事故を防止する"},
                                     {"pdf_page": 2, "text": "休暇の申請について"}])
        question = "工場の安全対策"
        with patch("semantic.ready", return_value=False):
            self.assertFalse(chunks.evidence(index, "C", question))
        result = chunks.evidence(index, "C", question)
        self.assertEqual(result[0]["pdf_page"], 1)
        self.assertEqual(result[0]["ranking"]["semantic"], 1)

    def test_kana_and_acronyms(self):
        index = chunks.KeywordIndex([{"pdf_page": 1, "text": "人工知能を使う"},
                                     {"pdf_page": 2, "text": "TRAIN の時刻表"}])
        with patch("semantic.ready", return_value=False):
            for text in ["じんこうちのうを教えて", "AI"]:
                self.assertEqual([c["pdf_page"] for c in chunks.evidence(index, "C", text)], [1])


if __name__ == "__main__":
    unittest.main()
