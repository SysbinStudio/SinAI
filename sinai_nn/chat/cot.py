"""自言自语式思考链：把真实推理轨迹渲染成第一人称内心独白。

数据来源：data/distilled_cot.json 是蒸馏 DeepSeek 思考模式得到的
「问题 → reasoning_content → 答案」样本库。它不是训练进模型权重的
知识，而是推理时的风格示范：命中相似问题时，借用 DS 的思路展开方式，
让用户看到「它怎么一步步想」，而不是冷冰冰的步骤标签。

重要边界：
- 答案仍来自 reasoning.py 的真实检索/内置常识/算式，cot 只负责「怎么说」，
  绝不拿蒸馏样本里的答案冒充检索结果（样本可能与本地知识库不一致）。
- 蒸馏样本是英文/中文混合的 DS 原始思考，按原样展示，不假装是模型自己生成的。
- 没有命中样本时也能工作：用模板把 trace 转成第一人称独白。
"""

import json
import os

from ..paths import PROJECT_ROOT
from .data import _bigrams

COT_PATH = os.path.join(PROJECT_ROOT, "data", "distilled_cot.json")

# 蒸馏时可能混进 CrossWOZ 的餐厅/酒店口语问句，它们不是知识问答，
# 当思考链示范只会带偏，加载时就过滤掉。
_DOMAIN_NOISE = (
    "饭庄", "餐厅", "人均", "给我发", "发一下", "地址", "电话", "几星",
    "星级", "预订", "入住", "退房", "门票", "怎么走", "烧麦", "离这",
    "推荐菜", "爆肚", "菜品", "好吃吗", "味道", "订位", "排队",
)

# 第一步独白的开头：按问题类型换口吻，避免千篇一律
_OPENERS = {
    "定义": "嗯，这个问题是问定义。",
    "原因": "嗯，这是在问原因，得想想背后的道理。",
    "比较": "嗯，要比较两个东西，先把区别点列清楚。",
    "事实": "嗯，这是个具体事实问题，查一下比较稳。",
    "开放": "嗯，这个问题有点开放，我先理一理。",
}

# 步骤 → 第一人称独白模板，{} 由 detail 填入
_STEP_MONOLOGUE = {
    "理解": ("我想想……{}",),
    "拆解": ("换个说法搜搜看：{}",),
    "检索": ("我去查了查：{}",),
    "筛选": ("这些结果得挑一挑：{}",),
    "综合": ("好，我把最贴切的那句拿出来：{}",),
    "计算": ("这是道算术题，直接算：{}",),
}


def load_cot_samples(path=None):
    """加载蒸馏思考链样本库；坏文件/缺失都返回空列表，不影响推理。"""
    target = path or COT_PATH
    if not os.path.exists(target):
        return []
    try:
        with open(target, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return []
    samples = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        question = str(item.get("q", "")).strip()
        reasoning = str(item.get("reasoning", "")).strip()
        if not question or not reasoning:
            continue
        if any(word in question for word in _DOMAIN_NOISE):
            continue
        samples.append({"q": question, "reasoning": reasoning})
    return samples


def find_similar_cot(query, samples=None, top_k=1, min_overlap=2):
    """按字符 bigram 重合度找最相关的 DS 思考链样本。

    只是风格示范，不参与答案正确性判断；重合太少就不硬套。
    """
    if samples is None:
        samples = load_cot_samples()
    if not samples or not query:
        return []
    query_grams = _bigrams(query)
    if not query_grams:
        return []
    scored = []
    for item in samples:
        overlap = len(query_grams & _bigrams(item["q"]))
        if overlap >= min_overlap:
            scored.append((overlap, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def _render_step(step, detail):
    """把一个真实 trace 步骤渲染成第一人称独白。"""
    templates = _STEP_MONOLOGUE.get(step)
    if templates:
        return templates[0].format(detail)
    return f"嗯，{step}：{detail}"


def build_monologue(query, trace, samples=None):
    """把 ``reason()`` 的轨迹渲染成自言自语文本，返回字符串。

    结构：
      1. 开头：按问题类型的一句话独白；
      2. 若有相似的 DS 样本，插入「参考思路」段（原文），并标注是蒸馏示范；
      3. 逐条把真实步骤转成第一人称独白；
      4. 结尾：答案由真实检索给出，这里只收尾。
    """
    lines = []
    question_type = "事实"
    for step, detail in trace:
        if step == "理解" and "问题类型：" in detail:
            question_type = detail.split("问题类型：", 1)[1].split("（", 1)[0].strip()
            break
    lines.append(_OPENERS.get(question_type, _OPENERS["开放"]))

    similar = find_similar_cot(query, samples=samples)
    if similar:
        lines.append("让我参考一下类似的思路，看它当时是怎么一步步琢磨的：")
        lines.append(similar[0]["reasoning"])

    for step, detail in trace:
        lines.append(_render_step(step, detail))
    return "\n".join(lines)


def format_monologue(query, trace):
    """便捷函数：直接拿到可打印的自言自语文本。"""
    return build_monologue(query, trace)
