"""提示词解析与自言自语思考链的离线测试。"""

import os
import tempfile
import unittest

from sinai_nn.chat import cot, prompt


class TestParseInstruction(unittest.TestCase):
    def test_empty(self):
        self.assertFalse(prompt.parse_instruction("")["knowledge"])

    def test_role_only_is_not_knowledge(self):
        parsed = prompt.parse_instruction("你是一个有帮助的助手")
        self.assertEqual(parsed["knowledge"], "")
        self.assertTrue(parsed["persona"])

    def test_fact_becomes_knowledge(self):
        parsed = prompt.parse_instruction("SinAI 用 NumPy 从零写的")
        self.assertIn("NumPy", parsed["knowledge"])

    def test_behavior_rules_are_not_knowledge(self):
        # 一整段用空格分隔的 system 提示词（无标点）不该被当成背景知识，
        # 否则用户设完提示词后问「s」也会把整段回显成答案。
        text = ("你是一个谨慎的编程助手 使用工具前先简要说明意图 "
                "只能访问工作区内的文件 修改文件前要清楚说明将改动什么 用中文回答")
        parsed = prompt.parse_instruction(text)
        self.assertEqual(parsed["knowledge"], "")
        self.assertIn("编程助手", parsed["persona"])

    def test_injection_relevant(self):
        fact = "SinAI 用 NumPy 从零写的"
        self.assertFalse(prompt.injection_relevant("s", fact))
        self.assertFalse(prompt.injection_relevant("它是什么", fact))
        self.assertTrue(prompt.injection_relevant("它是什么写的", fact))
        self.assertTrue(prompt.injection_relevant("NumPy", fact))
        self.assertTrue(prompt.injection_relevant("Python 是什么", fact))

    def test_think_switch(self):
        self.assertTrue(prompt.parse_instruction("请一步一步思考")["think_aloud"])
        self.assertTrue(prompt.parse_instruction("show chain of thought")["think_aloud"])
        self.assertFalse(prompt.parse_instruction("你好")["think_aloud"])

    def test_length_preference(self):
        self.assertTrue(prompt.parse_instruction("简短回答")["brief"])
        self.assertTrue(prompt.parse_instruction("详细解释一下")["verbose"])

    def test_adjust_max_new(self):
        self.assertLessEqual(prompt.adjust_max_new(30, "简洁"), 12)
        self.assertGreaterEqual(prompt.adjust_max_new(30, "详细"), 60)
        self.assertEqual(prompt.adjust_max_new(30, ""), 30)

    def test_length_cap(self):
        parsed = prompt.parse_instruction("事实" * 1000)
        self.assertLessEqual(len(parsed["knowledge"]), prompt.MAX_INSTRUCTION_CHARS)


class TestInjectIntoEvidence(unittest.TestCase):
    def test_injects_as_top_evidence(self):
        evidence = [{"title": "其他", "snippet": "x", "source": "web"}]
        result = prompt.inject_into_evidence(evidence, "背景：答案是42")
        self.assertEqual(result[0]["source"], "instruction")
        self.assertIn("42", result[0]["snippet"])
        self.assertEqual(result[1]["source"], "web")

    def test_no_knowledge_no_injection(self):
        evidence = [{"title": "x", "snippet": "y"}]
        self.assertEqual(prompt.inject_into_evidence(evidence, "你是助手"), evidence)


class TestCotSamples(unittest.TestCase):
    def test_load_and_find(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cot.json")
            data = [
                {"q": "素数是什么？", "reasoning": "先想定义……"},
                {"q": "光速是多少？", "reasoning": "嗯，查一下常数……"},
            ]
            import json
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False)
            samples = cot.load_cot_samples(path)
            self.assertEqual(len(samples), 2)
            hits = cot.find_similar_cot("素数是什么", samples=samples)
            self.assertEqual(hits[0]["q"], "素数是什么？")

    def test_broken_file_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "broken.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{bad json")
            self.assertEqual(cot.load_cot_samples(path), [])

    def test_monologue_uses_samples(self):
        samples = [{"q": "素数是什么？", "reasoning": "嗯，先想定义……再举例。"}]
        trace = [("理解", "问题类型：定义（内置常识命中）"),
                 ("检索", "内置常识命中，跳过 Web"),
                 ("综合", "引用 内置常识")]
        text = cot.build_monologue("素数是什么？", trace, samples=samples)
        self.assertIn("问题", text)  # 开头独白
        self.assertIn("参考一下类似的思路", text)  # 蒸馏样本段落
        self.assertIn("嗯，先想定义", text)
        self.assertIn("我去查了查", text)  # 真实 trace 被渲染成第一人称

    def test_monologue_without_samples_still_works(self):
        trace = [("理解", "问题类型：事实"),
                 ("检索", "离线知识库命中 1 条"),
                 ("综合", "引用 内置常识")]
        text = cot.build_monologue("某问题", trace, samples=[])
        self.assertIn("我去查了查", text)
        self.assertNotIn("示范", text)


if __name__ == "__main__":
    unittest.main()
