"""提示词注入：让 system / instruction 真正影响回答与思考链。

背景：OpenAI 兼容端点的 system message 以前被直接丢弃，窗口和 CLI 也
没有输入系统提示词的地方，所以「提示词注入不了」。本模块提供统一的
解析与注入入口，三处（API / 窗口 / CLI）共用。

能注入的东西：
- 背景知识：写进 system 的事实，作为最高优先级证据参与作答；
- 行为开关：「一步一步思考」「自言自语」→ 走推理并展示思考链，
  「简洁/简短」→ 缩短生成，「详细」→ 加长生成；
- 角色：仅用于展示标注，不假装字符级模型真的理解了角色扮演。

安全：注入的知识只作为「用户提供的上下文」证据，仍走已有的相关性
筛选，不绕过 Web/知识库的可信度门槛；长度有上限，避免撑爆上下文。
"""

import re

MAX_INSTRUCTION_CHARS = 500

_THINK_WORDS = ("一步一步", "一步步", "自言自语", "思考过程", "推理",
                "think step", "chain of thought", "cot", "为什么", "怎么想")
_BRIEF_WORDS = ("简洁", "简短", "一句话", "简短回答", "brief", "concise")
_VERBOSE_WORDS = ("详细", "展开", "具体说明", "详细解释", "detailed")

# 纯角色/礼貌套话，不算注入知识（避免把「你是一个助手」当证据）
_ROLE_ONLY = re.compile(
    r"^(你是|请扮演|你现在是|你的角色是|作为一个?).{0,40}(助手|AI|助理|角色|bot|模型)?[。！!.\s]*$",
    re.I,
)

# 角色设定 / 行为规范句：描述助手「应该怎么表現」，不是可作答的事实。
# 这类句子绝不能当背景知识注入——否则用户一旦设了 system 提示词，
# 问「s」「你好」之类都会被整段回显成答案（见 build_answer 的注入分支）。
_BEHAVIOR_MARKERS = (
    "你是", "请扮演", "你现在是", "你的角色是", "作为一个", "作为一",
    "使用工具", "只能", "不要", "必须", "请先", "先简要", "清楚说明",
    "用中文回答", "用英文回答", "请注意", "遵守", "遵循",
)

# 问句里的填充词：判断注入背景是否与问题相关时先剥掉，
# 避免「它是什么」靠「什么」蹭到任意含「什么」的提示词。
_QUERY_FILLER = (
    "是什么", "什么是", "什么叫", "为什么", "怎么样", "怎么", "如何",
    "哪里", "多少", "请问", "一下", "吗", "呢", "吧", "啊",
)


def has_substantive_query(query, min_core=2):
    """问题去掉疑问填充词后是否还有可回答的实词（如「s」「?」判 False）。"""
    core = (query or "").strip()
    for word in _QUERY_FILLER:
        core = core.replace(word, " ")
    core = re.sub(r"[\s?？!！,，。、~～]+", "", core)
    return len(core) >= min_core


def injection_relevant(query, knowledge, min_core=2):
    """问题是否有足够实质内容，值得用注入背景作答。

    只挡「s」「?」这类去掉疑问填充词后几乎没有实词的输入——它们没有
    可回答的对象，把背景整段回显出来只会像复读提示词。有实词时仍信任
    用户明确提供的背景（包含「它是什么写的」这类承接问法）。
    """
    return bool(knowledge) and has_substantive_query(query, min_core)


def parse_instruction(text):
    """解析 system / instruction 文本，返回行为开关与注入知识。

    返回 dict：
      think_aloud: 是否要求展示思考过程
      brief / verbose: 生成长度偏好
      knowledge: 可当证据的实质内容（可能为空）
      persona: 角色描述（仅展示用，可能为空）
    """
    value = (text or "").strip()[:MAX_INSTRUCTION_CHARS]
    result = {"think_aloud": False, "brief": False, "verbose": False,
              "knowledge": "", "persona": ""}
    if not value:
        return result

    lower = value.lower()
    result["think_aloud"] = any(word in lower for word in _THINK_WORDS)
    result["brief"] = any(word in value for word in _BRIEF_WORDS)
    result["verbose"] = any(word in value for word in _VERBOSE_WORDS)

    # 逐行分类：角色句归 persona，其余有实质内容的归 knowledge
    knowledge_parts = []
    for line in value.splitlines():
        line = line.strip()
        if not line:
            continue
        if _ROLE_ONLY.match(line):
            result["persona"] = result["persona"] or line
            continue
        # 去掉「背景：」这类标签前缀，再按句拆开
        line = re.sub(r"^(背景|补充|已知|记住|前提是|事实)[:：]\s*", "", line)
        for sentence in re.split(r"[。！!；;]+", line):
            sentence = sentence.strip()
            if not sentence:
                continue
            # 行为开关句（「请一步一步思考」「回答要简洁」）不是知识
            if any(word in sentence for word in _THINK_WORDS + _BRIEF_WORDS + _VERBOSE_WORDS):
                continue
            # 角色/行为约束（「你是…助手」「只能访问…」「用中文回答」）不是知识。
            # 用户粘贴的整段 system 提示词常以空格分隔、没有标点，会被当成
            # 一个大句子；这里按分句后逐句判定，命中即记 persona 而非知识。
            if any(word in sentence for word in _BEHAVIOR_MARKERS):
                result["persona"] = result["persona"] or sentence
                continue
            knowledge_parts.append(sentence)
    result["knowledge"] = " ".join(knowledge_parts).strip()[:MAX_INSTRUCTION_CHARS]
    return result


def inject_into_evidence(evidence, instruction):
    """把注入知识作为「用户提供的背景」塞进证据列表（放最前面）。

    只在有实质知识时注入；返回新的 evidence 列表，不改原对象。
    """
    parsed = parse_instruction(instruction) if isinstance(instruction, str) else {}
    knowledge = parsed.get("knowledge", "")
    if not knowledge:
        return evidence
    injected = {"title": "用户提供的背景", "snippet": knowledge,
                "url": "", "source": "instruction"}
    return [injected] + list(evidence)


def adjust_max_new(max_new, instruction, default=30, min_val=8, max_val=200):
    """按简洁/详细偏好调整生成长度。"""
    parsed = parse_instruction(instruction) if isinstance(instruction, str) else {}
    if parsed.get("brief"):
        return max(min_val, min(max_new, 12))
    if parsed.get("verbose"):
        return min(max_val, max(max_new, 60))
    return max_new
