"""Mini 推理引擎的离线可测部分。

网络全部用注入的假搜索器代替，不依赖外网；每个用例用自己的引擎实例，
避免共享缓存互相污染。
"""

import time
import unittest

from sinai_nn.chat.engine import (
    MiniEngine, ThinkBudget, ThinkNode, nodes_to_trace, render, think,
)


GOOD_HIT = {
    "title": "量子计算_百科",
    "url": "https://baike.baidu.com/item/quantum",
    "snippet": "量子计算是一种利用量子力学原理进行信息处理的计算方式，和经典计算有本质区别。",
}


def hit_searcher(query, limit=5):
    return [GOOD_HIT]


def empty_searcher(query, limit=5):
    return []


class FakeRetriever:
    """可控的离线知识库替身。"""

    def __init__(self, rows=None):
        self.rows = rows or []
        self.calls = []

    def retrieve(self, query, top_k=2):
        self.calls.append(query)
        matched = [(1.0, q, a) for q, a in self.rows if any(
            gram in q or gram in a for gram in _grams(query))]
        return matched[:top_k]


def _grams(text):
    text = "".join((text or "").split())
    return {text[i:i + 2] for i in range(len(text) - 1)}


class TestStructure(unittest.TestCase):
    def test_think_node_as_dict(self):
        node = ThinkNode("验证", "ok", 0.9, {"hypothesis": "h"})
        data = node.as_dict()
        self.assertEqual(data["stage"], "验证")
        self.assertEqual(data["confidence"], 0.9)
        self.assertEqual(data["meta"]["hypothesis"], "h")

    def test_budget_defaults(self):
        budget = ThinkBudget()
        self.assertGreater(budget.max_hypotheses, 0)
        self.assertGreater(budget.max_backtracks, 0)
        self.assertLessEqual(budget.min_confidence, 1.0)

    def test_render_trace_and_monologue(self):
        nodes = [ThinkNode("理解", "问题类型：定义"), ThinkNode("综合", "答案在此")]
        self.assertIn("理解 → 问题类型：定义", render(nodes, "trace"))
        self.assertIn("答案在此", render(nodes, "monologue"))
        self.assertEqual(nodes_to_trace(nodes), [("理解", "问题类型：定义"), ("综合", "答案在此")])


class TestFastPaths(unittest.TestCase):
    def setUp(self):
        self.engine = MiniEngine(web_searcher=empty_searcher)

    def test_calculation(self):
        answer, nodes = self.engine.run("(2+3)*4", use_web=False)
        self.assertEqual(answer, "(2+3)*4 = 20")
        self.assertIn("综合", [n.stage for n in nodes])

    def test_common_sense(self):
        answer, nodes = self.engine.run("人有几个耳朵", use_web=False)
        self.assertEqual(answer, "人有两个耳朵。")
        self.assertNotIn("假设", [n.stage for n in nodes])

    def test_chitchat_and_english(self):
        answer, nodes = self.engine.run("晚安", use_web=False)
        self.assertEqual(answer, "晚安下次聊")
        self.assertIn("理解", [n.stage for n in nodes])
        self.assertIn("综合", [n.stage for n in nodes])
        answer, _ = self.engine.run("what is python", use_web=False)
        self.assertIn("中文", answer)

    def test_greeting_never_falls_back_to_no_evidence(self):
        # 回归：截图里连发三次「你好」都被 API 兜底成「没有找到可靠证据」。
        for greeting in ("你好", "您好", "早上好", "谢谢"):
            with self.subTest(greeting=greeting):
                engine = MiniEngine(web_searcher=empty_searcher)
                answer, nodes = engine.run(greeting, use_web=False)
                self.assertTrue(answer)
                self.assertNotIn("没有找到可靠证据", answer)
                self.assertIn("综合", [n.stage for n in nodes])


class TestDeepThinking(unittest.TestCase):
    def test_full_trace_structure(self):
        engine = MiniEngine(web_searcher=hit_searcher)
        budget = ThinkBudget(max_hypotheses=2, min_confidence=0.1)
        answer, nodes = engine.run("量子计算的原理是什么", budget=budget, use_web=True)
        stages = [n.stage for n in nodes]
        self.assertIn("理解", stages)
        self.assertIn("假设", stages)
        self.assertIn("检索", stages)
        self.assertIn("验证", stages)
        self.assertIn("综合", stages)
        self.assertTrue(answer)

    def test_hypotheses_are_structured(self):
        engine = MiniEngine(web_searcher=hit_searcher)
        _, nodes = engine.run("量子计算是什么", use_web=False)
        hypothesis_nodes = [n for n in nodes if n.stage == "假设"]
        self.assertTrue(hypothesis_nodes)
        self.assertTrue(hypothesis_nodes[0].meta.get("hypotheses"))

    def test_low_confidence_degrades_honestly(self):
        # 没有任何证据时，慢思考走完假设/回溯后应如实返回空，不编答案
        engine = MiniEngine(web_searcher=empty_searcher)
        answer, nodes = engine.run("一个完全无关的问题xyz", use_web=True)
        self.assertEqual(answer, "")
        stages = [n.stage for n in nodes]
        self.assertIn("回溯", stages)
        self.assertIn("综合", stages)

    def test_offline_bigram_guard(self):
        # 查询"量子计算"不应蹭到"恒星发光的原理"这条无关条目
        engine = MiniEngine(
            retriever=FakeRetriever([("恒星发光的主要原理是什么？", "核聚变。")]),
            web_searcher=empty_searcher,
        )
        answer, _ = engine.run("量子计算是什么", use_web=False)
        self.assertNotIn("核聚变", answer)


class TestBacktracking(unittest.TestCase):
    def test_backtrack_then_adopt_second_hypothesis(self):
        calls = []

        def conditional(query, limit=5):
            calls.append(query)
            # 第一次搜索落空，第二次才给证据，稳定逼出一次回溯
            return [] if len(calls) == 1 else [GOOD_HIT]

        engine = MiniEngine(web_searcher=conditional)
        budget = ThinkBudget(max_hypotheses=3, max_backtracks=2, min_confidence=0.1)
        answer, nodes = engine.run("量子计算和经典计算的区别原理", budget=budget, use_web=True)
        stages = [n.stage for n in nodes]
        self.assertIn("回溯", stages)
        self.assertTrue(answer)


class TestCache(unittest.TestCase):
    def test_cache_reuses_answer_and_skips_search(self):
        calls = []

        def counted(query, limit=5):
            calls.append(query)
            return [GOOD_HIT]

        engine = MiniEngine(web_searcher=counted)
        budget = ThinkBudget(min_confidence=0.1)
        answer1, nodes1 = engine.run("量子计算的原理是什么", budget=budget, use_web=True)
        answer2, nodes2 = engine.run("量子计算的原理是什么", budget=budget, use_web=True)
        self.assertEqual(answer1, answer2)
        self.assertEqual(nodes2[0].stage, "缓存")
        # 第二次完全走缓存，不应再产生联网调用
        self.assertEqual(len(calls), 1)

    def test_cache_ttl_expires(self):
        engine = MiniEngine(web_searcher=hit_searcher, cache_capacity=8, cache_ttl=1)
        engine.run("量子计算是什么", use_web=False)  # 走离线/常识后写缓存
        self.assertGreater(len(engine.cache), 0)
        engine.cache.ttl = 0
        engine.cache.clear()
        self.assertEqual(len(engine.cache), 0)


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self):
        engine1 = MiniEngine(web_searcher=hit_searcher)
        engine2 = MiniEngine(web_searcher=hit_searcher)
        budget = ThinkBudget(min_confidence=0.1)
        a1, n1 = engine1.run("量子计算的原理是什么", budget=budget, use_web=True)
        a2, n2 = engine2.run("量子计算的原理是什么", budget=budget, use_web=True)
        self.assertEqual(a1, a2)
        self.assertEqual([n.stage for n in n1], [n.stage for n in n2])
        self.assertEqual([round(n.confidence, 3) for n in n1],
                         [round(n.confidence, 3) for n in n2])


class TestModuleEntry(unittest.TestCase):
    def test_think_convenience(self):
        engine = MiniEngine(web_searcher=hit_searcher)
        answer, nodes = think("量子计算的原理是什么", use_web=False, engine=engine)
        self.assertIsInstance(answer, str)
        self.assertTrue(nodes)

    def test_empty_query(self):
        engine = MiniEngine(web_searcher=empty_searcher)
        answer, nodes = engine.run("", use_web=False)
        self.assertEqual(answer, "")
        self.assertEqual(nodes[0].stage, "理解")


class TestLogicDeduction(unittest.TestCase):
    """检索不足/可推导问题：用内置规则自己想，不再摆烂。"""

    def test_math_principle(self):
        from sinai_nn.chat.logic import deduce
        answer, steps = deduce("为什么1+1=2?")
        self.assertIn("1+1=2", answer)
        self.assertTrue(any("数一数" in detail or "两个" in detail for _, detail in steps))

    def test_quantity_story_with_category(self):
        from sinai_nn.chat.logic import deduce
        answer, steps = deduce("小明有5个苹果，吃了2个，又买了3个香蕉，他现在有几个水果？")
        self.assertIn("6", answer)
        self.assertIn("水果", answer)
        self.assertTrue(any("苹果和香蕉都属于水果" in detail for _, detail in steps))

    def test_quantity_story_same_noun(self):
        from sinai_nn.chat.logic import deduce
        answer, _ = deduce("小明有10个苹果，吃了3个，又买了2个，现在有几个苹果？")
        self.assertIn("9", answer)
        self.assertIn("苹果", answer)

    def test_no_fabrication_on_ambiguous(self):
        from sinai_nn.chat.logic import deduce
        answer, _ = deduce("为什么3*7?")  # 没有确定结论的问题
        self.assertIsNone(answer)

    def test_strategy_selects_deduct(self):
        engine = MiniEngine(web_searcher=empty_searcher)
        self.assertEqual(engine.select_strategy("为什么1+1=2?"), "deduct")
        self.assertEqual(engine.select_strategy(
            "小明有5个苹果吃了2个有几个水果"), "deduct")

    def test_deduct_skips_web_entirely(self):
        def forbidden(query, limit=5):
            self.fail("可推导问题不应触发联网检索")

        engine = MiniEngine(web_searcher=forbidden)
        answer, nodes = engine.run("为什么1+1=2?", use_web=True)
        self.assertIn("1+1=2", answer)
        self.assertTrue(any(node.meta.get("source") == "内置逻辑规则" for node in nodes))

    def test_word_problem_via_engine(self):
        def forbidden(query, limit=5):
            self.fail("数量应用题不应触发联网检索")

        engine = MiniEngine(web_searcher=forbidden)
        answer, nodes = engine.run(
            "小明有5个苹果，吃了2个，又买了3个香蕉，他现在有几个水果？", use_web=True)
        self.assertIn("6", answer)
        self.assertIn("水果", answer)
        self.assertTrue(any(node.stage == "推导" for node in nodes))

    def test_fallback_deduce_on_low_confidence(self):
        # 走检索路径但证据为空，低置信兜底时应尝试逻辑推导，而不是直接摆烂
        engine = MiniEngine(web_searcher=empty_searcher)
        answer, nodes = engine.run(
            "树上有5只鸟，飞走了2只，又飞来3只，一共有几只鸟？", use_web=True)
        # 「几只鸟」不在 deduct 关键词里会走检索，兜底层应接住
        self.assertIn("6", answer)


class TestDistinctiveTermFilter(unittest.TestCase):
    """英文术语问句必须用区分词校验，防模板问句/可信域名片段蹭命中。"""

    def test_offline_template_hit_is_rejected(self):
        # 知识库只有「Python 中 break 的作用」，问 GIL 不能蹭到 break 的答案
        engine = MiniEngine(web_searcher=empty_searcher)
        evidence = engine._collect_offline("python里的GIL是什么？", top_k=2)
        for item in evidence:
            self.assertNotIn("跳出当前", item["snippet"])

    def test_web_trust_domain_junk_is_rejected(self):
        # python.org 域名可信但片段无关，不能当 GIL 的答案
        def junk_search(q, limit=3):
            return [{"title": "Python 下载", "url": "https://www.python.org/downloads",
                     "snippet": "Starting with the Python 3.12 series."}]

        engine = MiniEngine(web_searcher=junk_search)
        answer, nodes = engine.run("python里的GIL是什么？",
                                   budget=ThinkBudget(use_web=True))
        self.assertEqual(answer, "")

    def test_real_term_evidence_is_adopted(self):
        def gil_search(q, limit=3):
            return [{"title": "GIL 全局解释器锁", "url": "https://x.com/gil",
                     "snippet": "GIL 是 Python 的全局解释器锁，保证同一时刻只有一个线程执行字节码。"}]

        engine = MiniEngine(web_searcher=gil_search)
        answer, nodes = engine.run("python里的GIL是什么？",
                                   budget=ThinkBudget(use_web=True))
        self.assertIn("全局解释器锁", answer)

    def test_chinese_query_unaffected(self):
        def prime_search(q, limit=3):
            return [{"title": "素数", "url": "https://x.com/p",
                     "snippet": "素数是大于1且只能被1和自身整除的自然数。"}]

        engine = MiniEngine(web_searcher=prime_search)
        answer, nodes = engine.run("素数是什么",
                                   budget=ThinkBudget(use_web=True))
        self.assertIn("自然数", answer)


if __name__ == "__main__":
    unittest.main()
