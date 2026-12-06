"""蒸馏脚本的离线测试：不调用真实 API，只验解析、去重与合并。"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import distill


class TestParseItems(unittest.TestCase):
    def test_parses_clean_json(self):
        content = json.dumps({"items": [
            {"q": "水是什么？", "a": "水是一种无色无味的液体。"},
            {"q": "光速是多少？", "a": "约每秒三十万公里。"},
        ]}, ensure_ascii=False)
        self.assertEqual(distill.parse_items(content), [
            ("水是什么？", "水是一种无色无味的液体。"),
            ("光速是多少？", "约每秒三十万公里。"),
        ])

    def test_parses_json_code_block_with_preamble(self):
        content = ("好的，结果如下：\n```json\n"
                   + json.dumps({"items": [{"q": "天为什么是蓝的？", "a": "瑞利散射。"}]},
                                ensure_ascii=False)
                   + "\n```")
        self.assertEqual(distill.parse_items(content), [("天为什么是蓝的？", "瑞利散射。")])

    def test_filters_invalid_entries(self):
        content = json.dumps({"items": [
            {"q": "没有问号", "a": "答案"},
            {"q": "问题？", "a": ""},
            {"q": "短？", "a": "x" * 250},
            "不是对象",
            {"q": "有效问题？", "a": "有效答案"},
        ]}, ensure_ascii=False)
        self.assertEqual(distill.parse_items(content), [("有效问题？", "有效答案")])

    def test_rejects_non_json(self):
        with self.assertRaises(ValueError):
            distill.parse_items("抱歉，我无法回答")


class TestApplyItems(unittest.TestCase):
    def test_merges_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            knowledge = os.path.join(tmp, "knowledge.json")
            with open(knowledge, "w", encoding="utf-8") as handle:
                json.dump([["已有问题？", "已有答案"]], handle, ensure_ascii=False)
            with patch.object(distill, "KNOWLEDGE_PATH", knowledge):
                added = distill.apply_items([
                    ("已有问题？", "不该覆盖"),
                    ("新问题一？", "答案一"),
                    ("新问题二？", "答案二"),
                ])
            self.assertEqual(added, 2)
            with open(knowledge, encoding="utf-8") as handle:
                merged = json.load(handle)
            self.assertEqual(len(merged), 3)
            self.assertEqual(merged[0], ["已有问题？", "已有答案"])
            self.assertIn(["新问题一？", "答案一"], merged)


class TestDryRun(unittest.TestCase):
    def test_dry_run_does_not_need_key(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(distill.main(["--dry-run", "--count", "3", "--topic", "测试"]), 0)

    def test_missing_key_fails_cleanly(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(distill.main(["--count", "3"]), 2)

    def test_apply_only_does_not_call_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            generated = os.path.join(tmp, "distilled.json")
            knowledge = os.path.join(tmp, "knowledge.json")
            with open(generated, "w", encoding="utf-8") as handle:
                json.dump([["缓存问题？", "缓存答案"]], handle, ensure_ascii=False)
            with open(knowledge, "w", encoding="utf-8") as handle:
                json.dump([], handle, ensure_ascii=False)
            with patch.object(distill, "DISTILL_OUT", generated), \
                 patch.object(distill, "KNOWLEDGE_PATH", knowledge), \
                 patch.object(distill, "call_api", side_effect=AssertionError("不应调用 API")):
                self.assertEqual(distill.main(["--apply-only"]), 0)
            with open(knowledge, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), [["缓存问题？", "缓存答案"]])


if __name__ == "__main__":
    unittest.main()
