"""回答质量回归：Guard 误杀、确定性数学常数、实时信息与低质证据过滤。"""

import unittest

from sinai_nn.chat import guard
from sinai_nn.chat.data import retrieve_chat_reply
from sinai_nn.chat.engine import MiniEngine, ThinkBudget, render
from sinai_nn.chat.logic import constant_fractional_digits, deduce


def junk_web(q, limit=3):
    """复现日志里的两条低质网页证据：圆周长百科与天气站宣传语。"""
    return [
        {"title": "圆周长 - 百度百科", "url": "https://baike.baidu.com/item/圆周长/2631209",
         "snippet": "在物理学中，圆周长是一个基础的几何量，广泛应用于各种计算。"},
        {"title": "2345天气预报", "url": "https://tianqi.2345.com",
         "snippet": "15 小时之前 · 2345天气预报准确提供24小时、今天、明天、未来一周7天天气预报查询服务。"},
    ]


class TestMathExplainGuard(unittest.TestCase):
    def test_guard_allows_math_explanation(self):
        answer = "所以 1+1=2：它是「把两组各一个的东西合起来一共两个」这个事实的写法。"
        checked, blocked = guard.check(answer, "1+1为什么等于2")
        self.assertFalse(blocked)
        self.assertEqual(checked, answer)

    def test_deep_engine_does_not_report_security_block(self):
        engine = MiniEngine(web_searcher=junk_web)
        answer, nodes = engine.run("1+1为什么等于2", budget=ThinkBudget(use_web=True))
        self.assertIn("1+1=2", answer)
        self.assertNotIn("输出未通过安全校验", render(nodes))


class TestMathConstants(unittest.TestCase):
    def test_pi_and_e_digits(self):
        self.assertEqual(constant_fractional_digits("pi", 20), "14159265358979323846")
        self.assertEqual(constant_fractional_digits("pi", 15), "141592653589793")
        self.assertEqual(constant_fractional_digits("e", 20), "71828182845904523536")

    def test_pi_questions_from_log(self):
        engine = MiniEngine(web_searcher=junk_web)
        cases = (
            ("圆周率的前20位是什么？", "3.14159265358979323846"),
            ("推算圆周率的前15位", "3.141592653589793"),
            ("计算圆周率的前15位", "3.141592653589793"),
            ("根据微积分及其他数学知识，计算圆周率前15位", "3.141592653589793"),
        )
        for query, expected in cases:
            with self.subTest(query=query):
                answer, nodes = engine.run(query, budget=ThinkBudget(use_web=True))
                self.assertIn(expected, answer)
                self.assertNotIn("百度百科", answer)
                self.assertNotIn("输出未通过安全校验", render(nodes))

    def test_pi_both_counting_conventions(self):
        answer, _ = deduce("圆周率的前15位")
        self.assertIn("3.141592653589793", answer)
        self.assertIn("3.14159265358979", answer)


class TestRealtimeAndEvidenceGate(unittest.TestCase):
    def test_weather_promo_not_adopted(self):
        engine = MiniEngine(web_searcher=junk_web)
        answer, nodes = engine.run("明天天气怎么样？", budget=ThinkBudget(use_web=True))
        self.assertEqual(answer, "")
        self.assertNotIn("2345", answer)
        self.assertNotIn("好，我把最贴切的那句拿出来。", render(nodes).splitlines()[-1])

    def test_chitchat_corpus_not_used_for_questions(self):
        self.assertIsNone(retrieve_chat_reply("明天天气怎么样"))
        self.assertIsNone(retrieve_chat_reply("从河南到北京哪种交通工具最方便？"))

    def test_travel_common_sense(self):
        answer, _ = MiniEngine(web_searcher=junk_web).run(
            "从河南到北京哪种交通工具最方便？", budget=ThinkBudget(use_web=True))
        self.assertIn("高铁", answer)
        self.assertIn("河南", answer)


if __name__ == "__main__":
    unittest.main()
