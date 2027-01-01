"""Output Guard：模型输出到达终端/前端前的最后一道拦截。

三类拦截（原创实现）：
    1. 脏词/思维链泄漏：英文元提示词、蒸馏标记 → 判为污染，直接丢弃；
    2. 幻觉兜底格式：答案含"不知道/没有找到"时，统一成标准格式；
    3. 逻辑闭环：一句话答案若不含问题核心名词且不是算式结果，判为答非所问。

设计原则：Guard 只做"拦截/降级"，不编造答案。被拦下的输出交给上层
改用兜底回复，绝不让脏文本流到用户眼前。
"""

import re

# 1) 脏词：出现这些说明混进了蒸馏原文/英文思维链/提示词模板
_DIRTY_PATTERNS = (
    re.compile(r"\bThe user asks\b", re.I),
    re.compile(r"\bWe need (answer|to answer)\b", re.I),
    re.compile(r"\bKey points?\b", re.I),
    re.compile(r"\bStep\s*\d+\b", re.I),
    re.compile(r"\bDraft\b", re.I),
    re.compile(r"\bFinal only\b", re.I),
    re.compile(r"\bLet's craft\b", re.I),
    re.compile(r"\bNeed answer\b", re.I),
    re.compile(r"concise\s*<=\s*\d+", re.I),
    re.compile(r"no markdown headings/lists", re.I),
    re.compile(r"我们需要回答|要求最终答案|不要复述问题"),
)

# 英文占比过高（中文模型不该输出大段英文）
_LATIN_RE = re.compile(r"[A-Za-z]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 2) 兜底口径 → 标准格式（不带渠道标签，标签由展示层统一加）
_FALLBACK_MARKERS = ("不知道", "没有找到", "没有可靠", "无法回答", "不清楚",
                     "未找到", "不知道答案")
_NOT_FOUND_LINE = "未找到可靠信息"

# 3) 核心名词提取时剔除的疑问/虚词
_STOP_WORDS = ("什么", "怎么", "为什么", "是否", "多少", "哪里", "哪儿", "请问",
               "帮我", "一下", "的", "了", "吗", "呢", "啊", "？", "?", "，", ",",
               "。", ".", "在", "是", "有", "和", "与", "大概", "究竟")


def _latin_ratio(text):
    letters = len(_LATIN_RE.findall(text or ""))
    cjk = len(_CJK_RE.findall(text or ""))
    if letters + cjk == 0:
        return 0.0
    return letters / (letters + cjk)


def is_dirty(answer):
    """是否含脏词/英文思维链污染。"""
    if not answer:
        return False
    if any(pattern.search(answer) for pattern in _DIRTY_PATTERNS):
        return True
    # 大段英文（除非是纯 ASCII 算式结果如 "1+1=2"，那种不含空格连接词）
    if _latin_ratio(answer) > 0.55 and len(answer) > 12:
        return True
    return False


def core_nouns(query):
    """抽问题的核心名词（至少 2 字的实质片段），用于逻辑闭环校验。"""
    text = (query or "").strip()
    for word in _STOP_WORDS:
        text = text.replace(word, " ")
    parts = re.split(r"[\s，,。？?！!、；;]+", text)
    return [p for p in parts if len(p) >= 2]


def normalize_fallback(answer, query=None):
    """把"不知道"类答案统一成标准格式，返回 (答案, 是否改写)。"""
    if not answer:
        return _NOT_FOUND_LINE, True
    stripped = answer.strip()
    if any(marker in stripped for marker in _FALLBACK_MARKERS):
        return _NOT_FOUND_LINE, True
    return answer, False


def _is_greeting(query, answer):
    """是否是常见寒暄及其得体回应。

    寒暄的回复本来就不必重复问句里的字（「谢谢」→「不客气」、「您好」→
    「你好呀」），不能套事实题的 bigram 闭环校验，否则标准回复会被误杀。
    """
    from .data import chitchat_reply, greeting_reply, is_chitchat, is_latin_heavy
    value = (query or "").strip()
    if not value:
        return False
    reply = chitchat_reply(value) or greeting_reply(value)
    if reply and reply == (answer or "").strip():
        return True
    # 中文短寒暄（不含问号/疑问词）允许映射到任意礼貌回复；纯英文长句不算。
    return (is_chitchat(value) and not is_latin_heavy(value)
            and "?" not in value and "？" not in value)


def check(answer, query=None, *, allow_noun_check=True):
    """输出总检。返回 (最终答案, 是否被拦截)。

    - 空答案 → 原样透传（"" 表示"本层不作答"，上层有自己的兜底语义）；
    - 脏词命中 → ("", True)：调用方必须丢弃并给兜底回复；
    - 兜底口径 → (标准格式, True)：已规范化；
    - 逻辑闭环失败 → ("", True)：答非所问，丢弃。
    """
    if not answer:
        return "", False

    # 1) 脏词：直接丢弃，绝不重试污染内容
    if is_dirty(answer):
        return "", True

    # 2) 兜底格式规范化
    answer, changed = normalize_fallback(answer, query)

    # 3) 逻辑闭环：短问句 + 单句答案，答案与问题"零字面交集"才判答非所问。
    #    用 bigram 交集而非精确名词包含——"几个耳朵"vs"两个耳朵"这类
    #    量词差异不该误杀。长句（应用题）直接跳过。
    if allow_noun_check and not changed and query:
        short_query = len((query or "").strip()) <= 20
        single_sentence = len(re.split(r"[。！？!?；;]", answer.strip("。！？!?；; "))) <= 1
        pure_calc = bool(re.fullmatch(r"[\d\s+\-*/=×÷%.]+", answer.strip()))
        safe_fallback = "未开放" in answer or "尚未" in answer
        # 数学原理阐释（如「1+1为什么等于2」）解释的是概念本身，
        # 答案不会重复「等于」这类疑问词，不该按事实问答的字面闭环误杀。
        explanatory_math = (
            bool(re.search(r"为什么|原理|怎么理解|推导", query or ""))
            and bool(re.search(r"\d|[=+\-*/×÷]|一加一|合起来|个数", answer))
        )
        # 寒暄是社交用语，不是事实问答，跳过字面交集校验
        if short_query and single_sentence and not pure_calc and not safe_fallback \
                and not explanatory_math and not _is_greeting(query, answer):
            # 剔除疑问词后仍需有≥2字中文实词名词，闭环校验才有意义；
            # "为什么1+1=2"这类没有中文实词的，跳过（答案不会重复"为什么"）
            q_core = "".join(ch for ch in query if "\u4e00" <= ch <= "\u9fff")
            for word in _STOP_WORDS:
                q_core = q_core.replace(word, "")
            if len(q_core) >= 2:
                a_core = "".join(ch for ch in answer if "\u4e00" <= ch <= "\u9fff")
                q_grams = {q_core[i:i + 2] for i in range(len(q_core) - 1)}
                a_grams = {a_core[i:i + 2] for i in range(len(a_core) - 1)}
                # 完全零交集 → 判答非所问（如"李大钊在哪"答"三个臭皮匠"）
                if q_grams and a_grams and not (q_grams & a_grams):
                    return "", True

    return answer, changed
