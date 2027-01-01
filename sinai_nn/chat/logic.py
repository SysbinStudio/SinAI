"""纯逻辑推导层：检索不足时，用内置数学/逻辑规则自己想，而不是摆烂。

设计逻辑（原创实现，只借鉴"模型用自身能力做测试时推导"的思路）：
    深度思考模型在没有外部证据时，会调用自身学到的知识做演绎推理。
    本项目的小模型没有这种能力，但可以把一部分**确定性知识**写成规则：
      - 算术恒等式与数学原理（1+1=2 为什么成立）
      - 应用题的数量关系（有/吃了/买了/还剩 → 加减法）
      - 概念归类（苹果、香蕉都是水果）
      - 逻辑传递性（A>B, B>C ⟹ A>C）
    这些规则是"模型自身的参数"的可控替代：能对就对，不能就明确说不能，
    绝不编造、也不假装是检索来的证据。

对外接口：
    deduce(query) -> (answer, steps) 或 (None, [])
        steps 是 [(step, detail), ...]，可直接进 ThinkNode / 思考链渲染。
"""

import re
from decimal import Decimal, localcontext

# ---------------------------------------------------------------------------
# 数字解析：阿拉伯数字 + 中文数字
# ---------------------------------------------------------------------------
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def parse_number(text):
    """把「5」「五」「两」「十二」「3.5」解析成数值；失败返回 None。"""
    if text is None:
        return None
    value = (text or "").strip()
    if not value:
        return None
    # 阿拉伯数字（含小数）
    arabic = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value)
    if arabic:
        number = float(value)
        return int(number) if number.is_integer() else number
    # 中文整数：十/百/千 的简单组合，如 十二=12、二十五=25、二百=200
    if all(ch in _CN_DIGITS or ch in _CN_UNITS for ch in value):
        total = 0
        section = 0
        for ch in value:
            if ch in _CN_DIGITS:
                section = _CN_DIGITS[ch]
            else:
                unit = _CN_UNITS[ch]
                total += (section or 1) * unit
                section = 0
        total += section
        return total if total > 0 else None
    return None


# ---------------------------------------------------------------------------
# 概念归类：把具体名词归到上位类别，用于"苹果+香蕉=水果"这类题
# ---------------------------------------------------------------------------
_CATEGORIES = {
    "水果": ("苹果", "香蕉", "橘子", "橙子", "梨", "葡萄", "桃", "草莓", "西瓜", "芒果", "菠萝"),
    "水果店": (),
}
_OPPOSITES = {"多": "少", "大": "小", "高": "低", "长": "短", "快": "慢", "热": "冷"}


def category_of(noun):
    """返回名词所属的上位类别；没有归类返回 None。"""
    for category, members in _CATEGORIES.items():
        if not members:
            continue
        if any(member in noun for member in members):
            return category
    return None


# ---------------------------------------------------------------------------
# 应用题数量关系：抓住「有 N 个 X，吃了/买了 N 个 Y」这类叙述
# ---------------------------------------------------------------------------
# 增加 / 减少 的动词
_GAIN_VERBS = ("买了", "又买", "得到", "捡到", "送来", "增加", "加了", "摘了", "找到",
               "新增", "飞来", "飞来了", "又飞来")
_LOSE_VERBS = ("吃了", "吃掉", "用了", "丢了", "卖掉", "卖了", "送人",
               "减少", "坏了", "拿走", "飞走", "飞走了", "吃", "用掉", "去掉")
_HAVE_VERBS = ("有", "原有", "一开始有", "最初有")

_NUM = r"([0-9零〇一二两三四五六七八九十百千]+(?:\.[0-9]+)?)"
_CLASSIFIER = r"(?:个|只|条|本|支|块|颗|斤|千克|公斤|元|块)?"


# 事件正则：动词 + 数词 + 可选量词 + 可选名词。
# 中文里「吃了2个」常承前省略名词，名词为空时继承当前话题。
_NUM_PLAIN = r"[0-9零〇一二两三四五六七八九十百千]+(?:\.[0-9]+)?"
_EVENT_RE = re.compile(
    r"(又买了|又飞来|又买|又飞|买了|飞来|飞来了|吃了|吃掉|用了|用掉|丢了|卖了|送人|"
    r"拿走|飞走了|飞走|增加|减少|原有|一开始有|最初有|有)"
    r"\s*(" + _NUM_PLAIN + r")\s*" + _CLASSIFIER + r"\s*([\u4e00-\u9fa5]{0,2})"
)


def _solve_quantity_story(query):
    """数量增减应用题：有 N → 增减 → 问现在有几个/一共几个。"""
    if not any(verb in query for verb in _GAIN_VERBS + _LOSE_VERBS):
        return None
    if not any(word in query for word in ("几个", "多少", "一共", "总共", "还剩", "现在有")):
        return None

    steps = []
    balance = {}       # 名词 -> 数量
    last_noun = None   # 承前省略时继承的名词

    for match in _EVENT_RE.finditer(query):
        verb = match.group(1)
        number = parse_number(match.group(2))
        if number is None:
            continue
        noun = match.group(3).strip()
        # 名词尾巴可能粘上「现在」「有几」等，截到最先出现的虚词为止
        noun = re.split(r"(现在|他|她|它|一共|总共|还剩|请问|那么|那|有几|几个|多少|有)", noun)[0]
        noun = noun.rstrip("个只条本支块颗斤元")
        if not noun:
            # 截完为空：承前省略，继承上一个名词
            noun = last_noun or "个"
        else:
            last_noun = noun

        if verb in ("有", "原有", "一开始有", "最初有"):
            balance[noun] = balance.get(noun, 0) + number
            steps.append(("推导", f"一开始有 {number} 个{noun}"))
        elif verb in ("买了", "又买", "又买了", "增加", "飞来", "飞来了", "又飞来", "又飞"):
            balance[noun] = balance.get(noun, 0) + number
            steps.append(("推导", f"{verb} {number} 个{noun}，加上去"))
        else:  # 吃了 / 用了 / 丢了 / 飞走了 等减少
            balance[noun] = balance.get(noun, 0) - number
            steps.append(("推导", f"{verb} {number} 个{noun}，减掉"))

    if not balance or len(steps) < 2:
        return None

    # 问句在最后一个非空段：判断问的是上位类别、具体名词，还是统称
    segments = [part for part in re.split(r"[，,。？?；;]", query) if part.strip()]
    tail = segments[-1] if segments else query
    target = None
    if "水果" in tail and any(category_of(n) == "水果" for n in balance):
        target = "水果"
        total = sum(v for n, v in balance.items() if category_of(n) == "水果")
        steps.append(("推导", "苹果和香蕉都属于水果，把它们加减后合起来"))
    else:
        # 取问句里的名词（跳过「个/只」等量词），匹配已记录的实体
        question_nouns = [n for n in balance if n in tail and n != "个"]
        if question_nouns:
            target, total = question_nouns[0], balance[question_nouns[0]]
        elif "几" in tail or "多少" in tail:
            # 没点名具体东西，就问总数；用统称「个」回答
            target, total = "个", sum(balance.values())
        else:
            target, total = "个", sum(balance.values())
        steps.append(("推导", f"求的是{target}的总数"))

    if total < 0:
        steps.append(("推导", "数量出现负数，题意可能有歧义，我不硬算"))
        return None

    number = int(total) if float(total).is_integer() else total
    answer = f"现在有 {number} 个{target}。" if target != "水果" else f"现在有 {number} 个水果。"
    steps.append(("综合", answer))
    return answer, steps


# ---------------------------------------------------------------------------
# 数学常数：圆周率 / 自然常数 e 的任意精度小数位
# ---------------------------------------------------------------------------
# 用 Machin 公式 pi/4 = 4*arctan(1/5) - arctan(1/239) 与 e = sum(1/k!)
# 做 Decimal 高精度展开，完全确定、不依赖网络、不编造。
_PI_FRACTION_RE = re.compile(
    r"(?:圆周率|π|pi)"
    r"[^0-9零〇一二两三四五六七八九十]{0,12}"
    r"(?:前|小数点后|精确到|保留|算到|计算到|推算到)"
    r"\s*([0-9零〇一二两三四五六七八九十百]+)\s*(?:位|位小数|个数字)"
    r"|(?:前|小数点后|精确到|保留|算到|计算到|推算到)"
    r"\s*([0-9零〇一二两三四五六七八九十百]+)\s*(?:位|位小数|个数字)"
    r"[^0-9零〇一二两三四五六七八九十]{0,12}"
    r"(?:圆周率|π|pi)",
    re.I,
)
_E_FRACTION_RE = re.compile(
    r"(?:自然常数|自然对数的底|欧拉数|e\s*的值|常数\s*e)"
    r"[^0-9零〇一二两三四五六七八九十]{0,12}"
    r"(?:前|小数点后|精确到|保留|算到|计算到|推算到)"
    r"\s*([0-9零〇一二两三四五六七八九十百]+)\s*(?:位|位小数|个数字)",
    re.I,
)
_MAX_CONSTANT_DIGITS = 500


def _arctan_inv(x, precision):
    """arctan(1/x) 的泰勒展开，依赖当前 Decimal 上下文精度。"""
    x2 = x * x
    term = Decimal(1) / Decimal(x)
    total = term
    cutoff = Decimal(10) ** (-precision - 2)
    sign = -1
    k = 1
    while abs(term) > cutoff:
        term /= x2
        total += sign * term / (2 * k + 1)
        sign = -sign
        k += 1
    return total


def constant_fractional_digits(name, digits):
    """返回常数小数点后 ``digits`` 位数字字符串（不含前导 '3.' / '2.'）。"""
    n = int(digits)
    if n < 1 or n > _MAX_CONSTANT_DIGITS:
        return None
    with localcontext() as ctx:
        ctx.prec = n + 20
        if name == "pi":
            value = 4 * (4 * _arctan_inv(5, n) - _arctan_inv(239, n))
        else:
            value = Decimal(0)
            term = Decimal(1)
            cutoff = Decimal(10) ** (-n - 10)
            for k in range(n + 60):
                value += term
                term /= (k + 1)
                if term < cutoff:
                    break
        text = format(value, f".{n}f")
    return text.split(".")[1][:n]


def _math_constant_answer(query):
    """回答「圆周率前 N 位」「计算 π 小数点后 20 位」这类确定性常数问题。"""
    match = _PI_FRACTION_RE.search(query or "")
    name, integer, group = "pi", "3", match
    if not match:
        match = _E_FRACTION_RE.search(query or "")
        name, integer, group = "e", "2", match
    if not match:
        return None
    digits = parse_number(match.group(1) or match.group(2))
    if digits is None or digits != int(digits) or not (1 <= int(digits) <= _MAX_CONSTANT_DIGITS):
        return None
    n = int(digits)
    frac = constant_fractional_digits(name, n)
    label = "圆周率 π" if name == "pi" else "自然常数 e"
    formula = ("π/4 = 4·arctan(1/5) − arctan(1/239)"
               if name == "pi" else "e = Σ 1/k!")
    answer = f"{label} 的小数点后 {n} 位：{integer}.{frac}"
    if n >= 2:
        # 「前 N 位」有两种口径，都给出来，避免歧义
        answer += f"（若按含整数位的前 {n} 位计，则是 {integer}.{frac[:n - 1]}）"
    steps = [
        ("推导", f"{label} 是固定数学常数，用 {formula} 做高精度展开。"),
        ("计算", f"{integer}.{frac}"),
        ("综合", answer),
    ]
    return answer, steps


# ---------------------------------------------------------------------------
# 数学原理：为什么 1+1=2 这类
# ---------------------------------------------------------------------------
def _explain_math_principle(query):
    if "为什么" not in query and "原理" not in query and "怎么理解" not in query:
        return None
    if not re.search(r"\d|一|二|三", query):
        return None

    # 1+1=2 的计数解释
    if re.search(r"1\s*\+\s*1\s*=\s*2|一加一|1\+1", query):
        steps = [
            ("推导", "先想清楚数字是什么意思：1 表示「有一个」，2 表示「有两个」。"),
            ("推导", "1+1 就是把「一个东西」和「另外一个东西」放到一起。"),
            ("推导", "数一数：一个、两个——正好是两个，也就是数字 2。"),
            ("综合", "所以 1+1=2：它是「把两组各一个的东西合起来一共两个」这个事实的写法。"),
        ]
        return steps[-1][1], steps

    # 通用：为什么 a+b=c 的检验
    match = re.search(r"为什么\s*(\d+)\s*([+\-*/])\s*(\d+)", query)
    if match:
        left, op, right = match.group(1), match.group(2), match.group(3)
        step = {"+": "合起来", "-": "拿走", "*": "重复相加", "/": "平均分开"}[op]
        steps = [
            ("推导", f"{op} 这个运算的意思是：把数量{step}。"),
            ("推导", f"按这个规则算 {left}{op}{right}，结果可以自己验证。"),
        ]
        return None, steps  # 没算出确定结论，不硬编答案
    return None


# ---------------------------------------------------------------------------
# 逻辑规则：传递性、简单蕴含
# ---------------------------------------------------------------------------
def _solve_logic_rules(query):
    steps = []
    # A 比 B 大，B 比 C 大 ⟹ A 比 C 大
    chain = re.findall(r"([\u4e00-\u9fa5A-Za-z])\s*比\s*([\u4e00-\u9fa5A-Za-z])\s*(大|高|长|快|多)", query)
    if len(chain) >= 2:
        relations = {(a, b): cmp for a, b, cmp in chain}
        for (a, b), cmp in relations.items():
            for (c, d), cmp2 in relations.items():
                if b == c:
                    answer = f"{a} 比 {d} {cmp}。"
                    steps = [
                        ("推导", f"已知 {a} 比 {b} {cmp}，{b} 又比 {d} {cmp2}。"),
                        ("推导", f"「比…{cmp}」可以传递，所以 {a} 比 {d} {cmp}。"),
                        ("综合", answer),
                    ]
                    return answer, steps
    return None


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------
def deduce(query):
    """尝试纯逻辑推导。成功返回 (answer, steps)，失败返回 (None, steps 或 [])。"""
    query = (query or "").strip()
    if not query:
        return None, []

    # 顺序：确定性数学常数 → 数学原理 → 数量应用题 → 逻辑传递
    result = _math_constant_answer(query)
    if result:
        return result

    result = _explain_math_principle(query)
    if result and result[0]:
        return result
    if result:  # 有思路但没确定结论，先记着步骤
        steps = result[1]
    else:
        steps = []

    result = _solve_quantity_story(query)
    if result:
        return result

    result = _solve_logic_rules(query)
    if result:
        return result

    return None, steps
