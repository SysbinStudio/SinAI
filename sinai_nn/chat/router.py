"""意图路由层：规则 + 关键词把问题类型写死，不让小模型自己"悟"。

设计（原创实现）：
    2777 万参数的字符级模型不具备可靠的问题分类能力，靠它自己判断
    "这是在问定义还是问地点"只会猜错。所以路由完全由规则决定：

    MATH      纯算式/数学应用题  → 直接交 LogicLayer，不让生成插手
    LOCATION  在哪/地址/位置      → 检索时强制匹配含"位于/地址/省市区"的句子
    FACT      是什么/定义/介绍    → 常规事实检索
    REASON    为什么/原因/怎么    → 原因类检索
    CHAT      寒暄/闲聊/能力外    → 直接回应或拒答

路由只输出标签 + 关键词，不做生成。engine 按标签分发到不同策略。
"""

import re

# 路由标签
MATH = "MATH"
LOCATION = "LOCATION"
FACT = "FACT"
REASON = "REASON"
CHAT = "CHAT"

# MATH：算式符号 + 明确的计算动词
_MATH_PATTERN = re.compile(
    r"[\d零〇一二两三四五六七八九十百千]+(?:\.\d+)?\s*[+\-*/×÷^%]"
    r"|根号|sqrt|平方|立方|百分比|百分之"
)
_MATH_WORDS = ("算一下", "计算", "等于几", "等于多少", "几加几", "多少个", "几只", "几元")

# LOCATION：地点疑问词 + 地址特征词
_LOCATION_WORDS = ("在哪", "在哪里", "哪儿", "哪里", "地址", "位置", "坐落",
                   "位于", "怎么走", "地址为", "地处")
_LOCATION_STRONG = ("省", "市", "区", "县", "镇", "村", "路", "街", "号", "位于", "地址")

# REASON：原因/机制
_REASON_WORDS = ("为什么", "为何", "原因", "怎么回事", "为什么会", "凭什么",
                 "what why", "原因是")

# FACT：定义/事实
_FACT_WORDS = ("是什么", "什么是", "什么叫", "定义", "介绍", "有哪些", "谁是",
               "什么时候", "哪一年", "多长", "多高", "多少")

# CHAT：寒暄/能力外
_CHAT_WORDS = ("你好", "您好", "hi", "hello", "谢谢", "再见", "晚安", "早",
               "我喜欢你", "你是谁", "你叫什么")

# 纯英文输入（能力外）
_LATIN_HEAVY = re.compile(r"^[A-Za-z0-9\s.,?!'\"-]+$")


def route(query):
    """返回意图标签。优先级：MATH > LOCATION > REASON > FACT > CHAT。

    优先级理由：算式里可能含"多少"（ MATH「1+1等于多少」），必须先判 MATH；
    "北京在哪" 含 FACT 的"在哪"但属于 LOCATION，Location 要先于泛化 FACT。
    """
    text = (query or "").strip()
    if not text:
        return CHAT

    # 纯英文/拉丁字母输入：能力外（GIL 这类术语问句中文里夹英文不算）
    if _LATIN_HEAVY.match(text) and not re.search(r"[\u4e00-\u9fff]", text):
        return CHAT

    # MATH：算式符号，或 计算动词 + 数字
    if _MATH_PATTERN.search(text):
        return MATH
    if any(word in text for word in _MATH_WORDS) and re.search(r"\d|零|一|二|三|十", text):
        return MATH

    # LOCATION：明确的地点疑问词
    if any(word in text for word in _LOCATION_WORDS):
        return LOCATION

    # REASON
    if any(word in text for word in _REASON_WORDS):
        return REASON

    # FACT
    if any(word in text for word in _FACT_WORDS):
        return FACT

    # CHAT
    if any(word in text for word in _CHAT_WORDS):
        return CHAT

    # 默认当事实检索（宁可查证，不要乱闲聊）
    return FACT


def location_required(query):
    """LOCATION 类检索的答案必须命中这些词，否则判为无关。"""
    return list(_LOCATION_STRONG)


def is_math(query):
    return route(query) == MATH


def route_detail(query):
    """返回 (标签, 关键词/正则提示)，供思考链展示路由决策。"""
    label = route(query)
    hints = {
        MATH: "算式/数量 → 逻辑层直接算",
        LOCATION: "地点 → 只认含地址字段的证据",
        FACT: "事实 → 常规检索",
        REASON: "原因 → 原因类检索",
        CHAT: "对话 → 直接回应",
    }
    return label, hints[label]
