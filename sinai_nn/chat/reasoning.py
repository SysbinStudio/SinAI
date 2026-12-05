"""思维链推理：理解 → 拆解 → 检索 → 筛选 → 综合作答。

这不是大模型式的"涌现推理"，而是显式的、可查看的流程：
1. 识别问题类型（定义 / 事实 / 比较 / 原因 / 开放）；
2. 生成 1~3 条检索词（原问题、补上疑问词、去掉停用词）；
3. 用 WebSearch 取回证据，按与问题的字符 bigram 重合度打分；
4. 从高分证据中抽取最接近问题的句子作为答案；
5. 全程记录轨迹，用户可以看到每一步做了什么。

任何一步失败都降级：网络不可用 → 用离线知识库；证据质量低 → 如实说明。
"""

import re

from .data import KnowledgeRetriever, _bigrams, common_sense_answer, is_chitchat
from .web import web_search

_STOPWORDS = ("请问", "一下", "帮我", "告诉", "我想", "知道", "这个", "那个", "什么", "怎么", "为什么")
_QUESTION_SUFFIX = ("吗", "呢", "吧", "啊")
_MAX_EVIDENCE_CHARS = 220
_TITLE_SUFFIX = re.compile(r"[_\-—|].*$")
_NON_WORD = re.compile(r"[\s，,。.！!？?（）()《》「」\"'’‘:：]+")


def _title_key(text):
    """把标题归一成可比较的关键词，用于识别「整句查询只命中同名标题」。"""
    return _NON_WORD.sub("", _TITLE_SUFFIX.sub("", text or ""))


def build_context_query(query, context=""):
    """把最近两轮对话带到检索词里，处理「它多少钱」这类承接句。"""
    value = (query or "").strip()
    if not context:
        return value
    lines = [line.strip() for line in str(context).splitlines() if line.strip()][-2:]
    tail = " ".join(re.sub(r"^(问|答):", "", line) for line in lines).strip()
    if not tail or tail in value:
        return value
    joined = f"{tail[-80:]} {value}".strip()
    return joined[:160]


def classify_question(query):
    """识别问题类型，用于决定检索词怎么改写。"""
    text = (query or "").strip()
    if "为什么" in text or "原因" in text:
        return "原因"
    if any(token in text for token in ("对比", "比较", "区别", "哪个更", "好不好")):
        return "比较"
    if any(token in text for token in ("是什么", "什么是", "定义", "意思")):
        return "定义"
    if re.search(r"\d|几|谁|哪|何时|什么时候|多少|哪里|怎样|怎么样|如何", text):
        return "事实"
    return "开放"


def build_search_queries(query, question_type=None):
    """把一个问题拆成多条检索词：原句 + 关键词 + 类型补充。"""
    text = (query or "").strip().strip("".join(_QUESTION_SUFFIX))
    if not text:
        return []
    question_type = question_type or classify_question(text)
    queries = [text]

    # 关键词版：去掉疑问词和寒暄，避免"什么/怎么"稀释检索
    keywords = text
    for word in _STOPWORDS:
        keywords = keywords.replace(word, " ")
    keywords = re.sub(r"[?？!！,，。、\s]+", " ", keywords).strip()
    if keywords and keywords != text and len(keywords) >= 2:
        queries.append(keywords)

    # 类型补充：定义类补"定义 介绍"，原因类补"原因"
    suffix = {"定义": "定义 介绍", "原因": "原因", "比较": "区别 对比"}.get(question_type)
    if suffix and len(text) <= 30:
        queries.append(f"{text} {suffix}")

    unique = []
    for item in queries:
        if item not in unique:
            unique.append(item)
    return unique[:3]


def is_reliable_hit(query, score, threshold=0.22):
    """知识库命中是否可信。

    轻量 bigram 检索在短句/泛化问法上容易蹭到领域条目
    （如「Python 是什么」→「车型是#CX」），低分命中不应直接当答案。
    """
    return score >= threshold


def score_evidence(query, evidence):
    """证据与问题的相关度：摘要为主，标题轻量加权。

    摘要承载实际内容，标题常带「xxx是什么？」这类问句，
    直接加权会把标题党排在真正有定义的条目前面。
    离线知识库是本项目可控的高质量来源，额外加权，
    避免被同主题的大量网页证据淹没。
    """
    question_grams = _bigrams(query)
    if not question_grams:
        return 0.0
    title_grams = _bigrams(evidence.get("title", ""))
    snippet_grams = _bigrams(evidence.get("snippet", ""))
    overlap = len(question_grams & snippet_grams)
    title_bonus = len(question_grams & title_grams) * 0.15
    offline_bonus = 0.45 if evidence.get("source") == "offline" else 0.0
    return (overlap + title_bonus) / max(len(question_grams), 1) + offline_bonus


def _split_sentences(text):
    parts = re.split(r"(?<=[。！？.!?；;])", text or "")
    result = []
    for part in parts:
        sentence = part.strip()
        # 去掉搜索结果里的日期前缀和「…阅读更多」尾巴
        sentence = re.sub(r"^\d{4}年\d{1,2}月\d{1,2}日\s*[·•]?\s*", "", sentence)
        sentence = re.sub(r"[…\.]*\s*阅读更多\s*$", "", sentence).strip()
        if len(sentence) >= 8:
            result.append(sentence)
    return result


# 标题式/目录式句子不是答案，即使和问题的字面重合度很高
_ANSWER_EXCLUDE = (
    "是什么？", "是什么?", "怎么装", "什么是", "阅读更多", "点击", "查看详情",
    "本文", "这篇文章", "系列", "第1篇", "目录", "简介：",
)
_DEFINITION_PATTERN = re.compile(r"是(一种|一个|一款|指|由|位于)|定义为|是一种")


def extract_answer(query, evidence):
    """从证据里挑一句最贴近问题的句子作为答案。

    排序优先考虑：① 不是标题/目录句；② 定义句式；③ 与问题的重合度。
    """
    question_grams = _bigrams(query)
    candidates = []
    for item in evidence:
        # 离线知识库的答案本身就是完整可信的回答，不做逐句切分，
        # 避免「只依赖 NumPy…」这类承接句因不含问题关键词被判 0 分。
        if item.get("source") == "offline":
            answer = item.get("snippet", "").strip()
            if answer:
                candidates.append((2.0, answer, ""))
            continue
        for sentence in _split_sentences(item.get("snippet", ""))[:5]:
            if any(marker in sentence for marker in _ANSWER_EXCLUDE):
                continue
            grams = _bigrams(sentence)
            if not grams:
                continue
            relevance = len(question_grams & grams) / max(len(question_grams | grams), 1)
            definition_bonus = 0.35 if _DEFINITION_PATTERN.search(sentence) else 0.0
            # 太短的句子信息量低，轻微降权
            length_bonus = 0.12 if len(sentence) >= 18 else 0.0
            score = relevance + definition_bonus + length_bonus
            candidates.append((score, sentence, item.get("url", "")))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, sentence, url = candidates[0]
    if best_score < 0.15:
        return ""
    if len(sentence) > _MAX_EVIDENCE_CHARS:
        sentence = sentence[:_MAX_EVIDENCE_CHARS].rstrip() + "…"
    return f"{sentence}（来源：{url}）" if url else sentence


def reason(query, web_searcher=web_search, max_evidence=5, use_web=True, context=None):
    """执行思维链，返回 ``(answer, trace)``。

    ``trace`` 是 ``[("步骤名", "说明"), ...]``，便于窗口里逐行展示。
    ``web_searcher`` 可注入，便于测试时离线替身；``context`` 是最近对话文本，
    用于把「它多少钱」这类承接句补成可检索的问题。
    """
    query = (query or "").strip()
    trace = []
    if not query:
        return "", trace
    if is_chitchat(query):
        trace.append(("理解", "识别为闲聊/情感句，不做检索"))
        return "", trace

    # 1. 理解问题
    question_type = classify_question(query)
    # 内置常识兜底：Web 对这类高频常识问法召回很差，来源要如实标注。
    common = common_sense_answer(query)
    if common:
        trace.append(("理解", f"问题类型：{question_type}（内置常识命中）"))
        trace.append(("检索", "内置常识命中，跳过 Web"))
        trace.append(("综合", "引用 内置常识"))
        return common, trace
    effective_query = build_context_query(query, context)
    if effective_query != query:
        trace.append(("理解", f"问题类型：{question_type}（已带入对话上下文）"))
    else:
        trace.append(("理解", f"问题类型：{question_type}"))

    # 2. 拆解检索词
    queries = build_search_queries(effective_query, question_type)
    trace.append(("拆解", "检索词：" + " / ".join(queries)))

    # 3. 检索证据（先离线知识库，再 Web）
    evidence = []
    offline = KnowledgeRetriever().retrieve(effective_query, top_k=2)
    accepted = 0
    # 用去掉疑问词后的实质词做门槛，避免「是什么」这类通用词蹭到
    # CrossWOZ 的酒店/餐厅条目（如「量子计算是什么」→「高档型酒店」）。
    keywords = queries[1] if len(queries) > 1 else effective_query
    key_grams = _bigrams(keywords)
    for _, question, answer in offline:
        hit = key_grams & (_bigrams(question) | _bigrams(answer))
        if not hit:
            continue
        evidence.append({"title": question, "snippet": answer, "url": "", "source": "offline"})
        accepted += 1
    if accepted:
        trace.append(("检索", f"离线知识库命中 {accepted} 条"))

    if use_web:
        # 已命中离线证据时只搜第一条检索词；没有才多试几条，
        # 避免定义类问题把 3 条检索词全搜一遍（慢且冗余）。
        web_budget = 1 if evidence else 2
        for search_query in queries[:web_budget]:
            results = web_searcher(search_query, limit=3)
            if results:
                trace.append(("检索", f"Web 命中 {len(results)} 条：{search_query}"))
                evidence.extend(results)
            if len(evidence) >= max_evidence * 2:
                break

    if not evidence:
        trace.append(("检索", "没有找到任何证据"))
        return "", trace

    # 4. 筛选与证据打分
    scored = [(score_evidence(effective_query, item), item) for item in evidence]
    scored = [(score, item) for score, item in scored if score > 0.01]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = [item for _, item in scored[:max_evidence]]
    if not top:
        trace.append(("筛选", "证据相关度太低，放弃作答"))
        return "", trace
    # 整句只命中同名网页标题（如「星际穿越」→ 百科词条）不算回答；
    # 离线知识库的「标题」就是问题本身，不能按这条规则误杀。
    query_key = _title_key(query)
    title_echoes = [item for item in top
                    if item.get("source") != "offline"
                    and _title_key(item.get("title", "")) == query_key]
    if query_key and question_type == "开放" and title_echoes and len(title_echoes) == len(top):
        trace.append(("筛选", "只命中同名标题，不像真实问题，放弃作答"))
        return "", trace
    trace.append(("筛选", f"保留 {len(top)} 条，最高相关度 {scored[0][0]:.2f}"))

    # 5. 综合作答
    answer = extract_answer(effective_query, top)
    if not answer:
        trace.append(("综合", "证据里没有能直接回答的句子"))
        return "", trace
    trace.append(("综合", f"引用 {top[0].get('title', '未知来源')[:40]}"))
    return answer, trace


def format_trace(trace):
    """把轨迹渲染成可打印的多行文本。"""
    return "\n".join(f"  {step} → {detail}" for step, detail in trace)


if __name__ == "__main__":
    import sys
    question = " ".join(sys.argv[1:]) or "Python 是什么"
    answer, steps = reason(question)
    print("推理轨迹：")
    print(format_trace(steps))
    print("\n答案：", answer or "（无可靠证据）")
