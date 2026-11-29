"""CrossWOZ 语料接入测试。数据文件缺失时自动跳过，不影响干净仓库跑测试。"""

import json
import os
import unittest

from prepare_crosswoz import clean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(ROOT, "data", "crosswoz", "crosswoz_corpus.txt")
KNOWLEDGE_PATH = os.path.join(ROOT, "data", "crosswoz", "crosswoz_knowledge.json")
SOURCE_PATH = os.path.join(ROOT, "data", "crosswoz", "train.json.zip")

from sinai_nn.chat.data import (  # noqa: E402
    CORPUS, CORPUS_SOURCES, KNOWLEDGE, CharTokenizer, KnowledgeRetriever,
)


@unittest.skipUnless(os.path.exists(CORPUS_PATH) and os.path.exists(KNOWLEDGE_PATH),
                     "未找到 data/crosswoz/crosswoz_corpus.txt，请先运行 prepare_crosswoz.py")
class TestCrossWOZData(unittest.TestCase):
    def test_prepared_files(self):
        with open(CORPUS_PATH, encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        self.assertGreater(len(lines), 10000)
        self.assertEqual(len(lines) % 2, 0, "语料必须是问答交替的偶数行")
        with open(KNOWLEDGE_PATH, encoding="utf-8") as handle:
            pairs = json.load(handle)
        self.assertGreater(len(pairs), 1000)
        self.assertTrue(all(len(pair) == 2 for pair in pairs))

    def test_data_module_loaded_external(self):
        self.assertGreater(CORPUS_SOURCES["CrossWOZ"], 10000)
        self.assertGreater(len(KNOWLEDGE), 1000)
        self.assertGreater(CharTokenizer(CORPUS).vocab_size, 1000)

    def test_retriever_finds_crosswoz_answer(self):
        with open(KNOWLEDGE_PATH, encoding="utf-8") as handle:
            question, answer = json.load(handle)[0]
        hits = KnowledgeRetriever().retrieve(question)
        self.assertTrue(hits)
        self.assertEqual(hits[0][2], answer)


@unittest.skipUnless(os.path.exists(SOURCE_PATH), "未找到 CrossWOZ 原始 zip")
class TestConversion(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean("你好\r\n 世界 "), "你好 世界")

    def test_load_pairs_from_zip(self):
        from prepare_crosswoz import load_pairs
        pairs = load_pairs(SOURCE_PATH)
        self.assertGreater(len(pairs), 10000)
        self.assertTrue(all(user and system for user, system in pairs[:50]))


if __name__ == "__main__":
    unittest.main()
