"""思维链推理与 Web 检索的离线可测部分。

网络请求全部用注入的假搜索器替代，测试不依赖外网。
"""

import os
import tempfile
import unittest

from sinai_nn.chat.data import common_sense_answer, is_chitchat
from sinai_nn.chat.reasoning import (
    _format_source, build_context_query, build_search_queries, classify_question,
    extract_answer, format_trace, reason, score_evidence, try_calculate,
)
from chat import build_answer
from sinai_nn.chat.web import _parse_bing, web_search


FAKE_RESULTS = [
    {
        "title": "Python（计算机编程语言）",
        "url": "https://example.com/python",
        "snippet": "2024年1月1日 · Python 是一种高级、通用、解释型开源编程语言，由 Guido van Rossum 于 1991 年首次发布。阅读更多",
    },
    {
        "title": "Python 是什么？怎么装",
        "url": "https://example.com/fake",
        "snippet": "一、Python 是什么？ 简单说：Python 是一种编程语言。",
    },
]


def fake_searcher(query, limit=5):
    return FAKE_RESULTS[:limit]


class TestQuestionUnderstanding(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify_question("Python 是什么"), "定义")
        self.assertEqual(classify_question("为什么天是蓝的"), "原因")
        self.assertEqual(classify_question("A 和 B 的区别"), "比较")
        self.assertEqual(classify_question("今天天气怎么样"), "事实")
        self.assertEqual(classify_question("人有几个耳朵"), "事实")

    def test_build_search_queries(self):
        queries = build_search_queries("请问 Python 是什么？")
        self.assertTrue(queries)
        self.assertIn("请问 Python 是什么".replace("？", ""), queries[0])
        self.assertTrue(any("定义" in item for item in queries))
        self.assertEqual(len(queries), len(set(queries)))

    def test_search_query_expansion(self):
        queries = build_search_queries("怎么安装 Python")
        self.assertTrue(any("方法" in item for item in queries), queries)
        self.assertTrue(any("编程" in item for item in queries), queries)
        self.assertEqual(len(queries), len(set(queries)))

    def test_empty_query(self):
        self.assertEqual(build_search_queries(""), [])


class TestEvidenceScoring(unittest.TestCase):
    def test_relevant_scores_higher(self):
        query = "Python 是什么"
        relevant = score_evidence(query, FAKE_RESULTS[0])
        irrelevant = score_evidence(query, {"title": "今天天气", "snippet": "天气预报说今天有雨"})
        self.assertGreater(relevant, irrelevant)

    def test_offline_source_bonus(self):
        item = {"title": "问", "snippet": "答", "source": "offline"}
        plain = dict(item, source="web")
        self.assertGreater(score_evidence("问", item), score_evidence("问", plain))

    def test_trusted_source_ranks_higher(self):
        base = {"title": "Python 编程", "snippet": "Python 是一种编程语言介绍"}
        trusted = dict(base, url="https://baike.baidu.com/item/Python")
        low = dict(base, url="https://wenku.baidu.com/view/123")
        self.assertGreater(score_evidence("Python 是什么", trusted),
                           score_evidence("Python 是什么", low))

    def test_source_url_is_decoded_and_shortened(self):
        url = "https://baike.baidu.com/item/Python%20%E7%BC%96%E7%A8%8B?from=search"
        shown = _format_source(url)
        self.assertIn("baike.baidu.com", shown)
        self.assertIn("Python 编程", shown)
        self.assertNotIn("%E", shown)
        self.assertNotIn("from=search", shown)

    def test_extract_answer_prefers_definition(self):
        answer = extract_answer("Python 是什么", FAKE_RESULTS)
        self.assertIn("Python 是一种", answer)
        self.assertNotIn("阅读更多", answer)
        self.assertIn("example.com", answer)

    def test_extract_answer_skips_question_title(self):
        title_only = [{"title": "Python 是什么？", "snippet": "一、Python 是什么？", "url": "u"}]
        self.assertEqual(extract_answer("Python 是什么", title_only), "")


class TestReasoningFlow(unittest.TestCase):
    def test_trace_structure(self):
        # 用一个没有被内置常识收录的问题，确保走完整的拆解/检索/筛选流程
        answer, trace = reason("量子计算的原理是什么", web_searcher=fake_searcher)
        steps = [step for step, _ in trace]
        self.assertIn("理解", steps)
        self.assertIn("拆解", steps)
        self.assertIn("检索", steps)
        self.assertIn("筛选", steps)
        self.assertIn("综合", steps)
        self.assertTrue(answer)
        self.assertIn("→", format_trace(trace))

    def test_offline_only(self):
        def forbidden(*args, **kwargs):
            self.fail("use_web=False 时不应调用 web_searcher")

        answer, trace = reason("用了什么框架", web_searcher=forbidden, use_web=False)
        self.assertIn("NumPy", answer)
        self.assertTrue(any("离线知识库命中" in detail for _, detail in trace))

    def test_no_evidence_degrades_gracefully(self):
        answer, trace = reason("一个完全无关的问题xyz", web_searcher=lambda *a, **k: [])
        self.assertEqual(answer, "")
        self.assertTrue(any("没有找到任何证据" in detail or "相关度太低" in detail
                            for _, detail in trace))

    def test_empty_query(self):
        self.assertEqual(reason("", web_searcher=fake_searcher), ("", []))


class TestChitChatGuard(unittest.TestCase):
    def test_is_chitchat(self):
        self.assertTrue(is_chitchat("我喜欢你"))
        self.assertTrue(is_chitchat("晚安"))
        self.assertFalse(is_chitchat("Python 是什么"))
        self.assertFalse(is_chitchat("今天天气怎么样"))

    def test_reason_skips_chitchat(self):
        def forbidden(*args, **kwargs):
            self.fail("闲聊句不应触发检索")

        answer, trace = reason("晚安", web_searcher=forbidden)
        # 闲聊也必须有得体回应；空串会被 API 误兜底成「没有找到可靠证据」。
        self.assertEqual(answer, "晚安下次聊")
        self.assertTrue(any("闲聊" in detail for _, detail in trace))
        self.assertFalse(any(step == "检索" for step, _ in trace))

    def test_reason_english_greeting(self):
        def forbidden(*args, **kwargs):
            self.fail("英文寒暄不应触发检索")

        answer, trace = reason("hello!", web_searcher=forbidden)
        self.assertEqual(answer, "你好呀有什么可以帮你的吗")
        self.assertFalse(any(step == "检索" for step, _ in trace))

    def test_reason_english_identity(self):
        def forbidden(*args, **kwargs):
            self.fail("英文身份问法不应触发检索")

        answer, trace = reason("hi, what's your name", web_searcher=forbidden)
        self.assertIn("SinAI", answer)
        self.assertFalse(any("Web 命中" in detail for _, detail in trace))

    def test_reason_latin_question_no_web(self):
        def forbidden(*args, **kwargs):
            self.fail("纯英文问题不应触发检索")

        answer, trace = reason("what is Python", web_searcher=forbidden)
        self.assertIn("中文", answer)
        self.assertFalse(any(step == "检索" for step, _ in trace))

    def test_reason_rejects_same_title_echo(self):
        hits = [{
            "title": "星际穿越_百度百科",
            "url": "https://example.com/interstellar",
            "snippet": "《星际穿越》是一部由克里斯托弗·诺兰执导的科幻电影。",
        }]
        answer, trace = reason("星际穿越", web_searcher=lambda *a, **k: hits)
        self.assertEqual(answer, "")
        self.assertTrue(any("同名标题" in detail for _, detail in trace))


class TestContextAwareReasoning(unittest.TestCase):
    def test_build_context_query(self):
        merged = build_context_query("它多少钱", "问:故宫门票\n答:旺季60元")
        self.assertIn("故宫门票", merged)
        self.assertIn("它多少钱", merged)
        self.assertEqual(build_context_query("Python 是什么", ""), "Python 是什么")

    def test_reason_searches_with_context(self):
        seen = []

        def searcher(query, limit=5):
            seen.append(query)
            return []

        reason("它多少钱", web_searcher=searcher,
               context="问:故宫门票\n答:旺季60元")
        self.assertTrue(any("故宫门票" in query for query in seen))

    def test_standalone_question_does_not_inherit_context(self):
        """自带主语的新问题不能继承上一轮答案，否则会串台。"""
        context = "问:对数是什么\n答:对数的定义是: 如果a^x=N... (来源: baike.baidu.com)"
        for question in ("素数是什么", "这个项目是用于啥用的?"):
            merged = build_context_query(question, context)
            self.assertEqual(merged, question)
            self.assertNotIn("对数", merged)

    def test_context_never_carries_answer(self):
        """即使是承接句，也只带上轮问题，不带答案里的来源标注。"""
        merged = build_context_query(
            "它多少钱", "问:故宫门票\n答:旺季60元 (来源: example.com)")
        self.assertIn("故宫门票", merged)
        self.assertNotIn("60元", merged)
        self.assertNotIn("来源", merged)


class TestCommonSenseFallback(unittest.TestCase):
    def test_common_sense_answer(self):
        self.assertEqual(common_sense_answer("人有几个耳朵？"), "人有两个耳朵。")
        self.assertIsNone(common_sense_answer("量子计算是什么"))

    def test_project_intro_answer(self):
        for question in ("这个项目是用于啥用的?", "这个项目是干嘛用的", "SinAI 是什么"):
            answer = common_sense_answer(question)
            self.assertIn("SinAI", answer)
            self.assertIn("NumPy", answer)

    def test_programming_common_sense_variants(self):
        cases = {
            "git 怎么提交代码": "git commit",
            "for 循环怎么用": "for x in",
            "python 怎么定义函数": "def",
            "JSON 是什么": "数据交换格式",
            "HTML 是什么": "标记语言",
            "css 是什么": "样式",
            "什么是 api": "接口",
        }
        for question, expected in cases.items():
            answer = common_sense_answer(question)
            self.assertIsNotNone(answer, question)
            self.assertIn(expected, answer, question)

    def test_reason_uses_common_sense_without_web(self):
        def forbidden(*args, **kwargs):
            self.fail("内置常识命中时不应触发 Web 检索")

        answer, trace = reason("人有几个耳朵", web_searcher=forbidden)
        self.assertEqual(answer, "人有两个耳朵。")
        self.assertTrue(any("内置常识" in detail for _, detail in trace))
        self.assertFalse(any(step == "拆解" for step, _ in trace))


class TestDirectCalculation(unittest.TestCase):
    def test_basic_expressions(self):
        cases = {
            "1+1": "2",
            "(2+3)*4": "20",
            "10/4": "2.5",
            "2^10": "1024",
            "算一下 3+5等于多少": "8",
            "（２＋３）＊４": "20",
            "人有几个耳朵？": None,
            "Python 是什么": None,
            "2026-12-05": None,
        }
        for query, expected in cases.items():
            answer, expression, error = try_calculate(query)
            if expected is None:
                self.assertIsNone(expression, query)
            else:
                self.assertEqual(answer, expected, query)
                self.assertIsNone(error, query)

    def test_functions_and_constants(self):
        self.assertEqual(try_calculate("sqrt(9)+1")[0], "4")
        self.assertEqual(try_calculate("round(10/3, 2)")[0], "3.33")
        self.assertEqual(try_calculate("max(1, 9) - 2")[0], "7")
        self.assertEqual(try_calculate("pi*2")[0], "6.28318530718")

    def test_invalid_expressions_are_reported(self):
        self.assertEqual(try_calculate("1/0")[2], "除数不能为 0")
        self.assertEqual(try_calculate("1++")[2], "算式格式不对或含有不支持的写法")
        self.assertEqual(try_calculate("2**10000")[2], "指数太大")
        # 非算术文本不能被当成算式，更不会执行任何代码
        for query in ("__import__('os').system('echo hi')", "1+1; import os"):
            self.assertEqual(try_calculate(query), (None, None, None), query)

    def test_reason_and_chat_skip_web_and_model(self):
        def forbidden(*args, **kwargs):
            self.fail("算式命中时不应触发 Web 检索")

        answer, trace = reason("1+1", web_searcher=forbidden)
        self.assertEqual(answer, "1+1 = 2")
        self.assertTrue(any(step == "计算" for step, _ in trace))
        self.assertFalse(any(step == "拆解" for step, _ in trace))
        self.assertEqual(build_answer("(2+3)*4", None, None, None),
                         [("计算", "(2+3)*4 = 20")])


class TestWebParsing(unittest.TestCase):
    def test_parse_bing_html(self):
        page = '''
        <li class="b_algo"><h2><a href="https://example.com/1">标题 A</a></h2>
        <p>2024年1月1日 · 摘要 A</p></li>
        <li class="b_algo"><h2><a href="https://example.com/2">标题 B</a></h2>
        <p>摘要 B</p></li>
        <li class="b_algo"><div>没有标题的结果</div></li>
        '''
        results = _parse_bing(page, limit=5)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "标题 A")
        self.assertEqual(results[0]["url"], "https://example.com/1")
        self.assertIn("摘要 B", results[1]["snippet"])

    def test_parse_changed_layout_returns_empty(self):
        self.assertEqual(_parse_bing("<html>结构变了</html>", limit=5), [])

    def test_web_search_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            from sinai_nn.chat import web as web_module
            original = web_module.CACHE_DIR
            web_module.CACHE_DIR = tmp
            try:
                # web_search 内部直接调用 _fetch，这里只验证缓存读写本身
                web_module._write_cache("cache test", FAKE_RESULTS)
                cached = web_module._read_cache("cache test", max_age=3600)
                self.assertEqual(cached, FAKE_RESULTS)
                self.assertEqual(web_module._read_cache("cache test", max_age=0), [])
            finally:
                web_module.CACHE_DIR = original


if __name__ == "__main__":
    unittest.main()
