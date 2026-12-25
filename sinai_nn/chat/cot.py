"""自言自语式思考链：把真实推理轨迹渲染成第一人称内心独白。

重要边界（2026-12-12 修正）：
- 思考链只反映**本次推理的真实轨迹**，全部中文，不粘贴任何外部原文。
- 早期版本会把 data/distilled_cot.json 里命中的蒸馏样本 reasoning 原样
  插进独白，结果大量英文原始 CoT（"We need answer Chinese, concise <=120
  chars..."）和元提示词泄漏到中文思考链里，且字符 bigram 只要重合 2 个
  就会误命中（"为什么1+1=2" 命中 "为什么列表推导式比循环慢"）。
  现已移除该展示逻辑；样本库仅保留为离线分析用途，并加语言/元提示过滤。
- 答案仍来自 reasoning.py / engine.py 的真实检索、内置常识与逻辑推导，
  cot 只负责「怎么说」，绝不拿样本里的答案冒充推理结果。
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

# 元提示词/蒸馏指令泄漏标记：出现这些就不是可用的思路样本
_META_MARKERS = (
    "we need", "we should", "we can", "let's craft", "let's think",
    "final only", "need answer", "the user asks", "concise <=",
    "no markdown", "answer in natural chinese", "我们需要回答",
    "要求最终答案", "不要复述问题", "不要markdown", "不超过120字",
)

# 相似度计算时剔除的虚词字符：只留实质内容做 bigram
_STOP_CHARS = set("为什吗呢啊么怎如哪请问？?。，,！! 的了")

# 第一步独白的开头：按问题类型换口吻，避免千篇一律
_OPENERS = {
    "定义": "嗯，这个问题是问定义。",
    "原因": "嗯，这是在问原因，得想想背后的道理。",
    "比较": "嗯，要比较两个东西，先把区别点列清楚。",
    "事实": "嗯，这是个具体事实问题，查一下比较稳。",
    "推导": "嗯，这道题能靠规则自己想明白，不用查。",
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
    "推导": ("顺着规则往下推：{}",),
    "假设": ("我先猜一种可能：{}",),
    "验证": ("验证一下这条线索：{}",),
    "回溯": ("这条不太靠谱，换个方向再想想。{}",),
    "缓存": ("这个问题我刚想过，答案还记得：{}",),
}


def _usable_reasoning(text):
    """判断一段 reasoning 是否是可展示的中文思路（不是英文/元提示词）。"""
    text = str(text or "").strip()
    if not text:
        return False
    if any(marker in text.lower() for marker in _META_MARKERS):
        return False
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    # 中文为主：拉丁字母不能超过汉字数的三成（允许 Python 这类术语少量出现）
    return latin <= max(2, cjk * 0.35)


def load_cot_samples(path=None):
    """加载蒸馏样本库；坏文件/缺失/英文/元提示词样本都跳过。

    样本库仅供离线分析，不再用于思考链展示。
    """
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
        if not _usable_reasoning(reasoning):
            continue
        samples.append({"q": question, "reasoning": reasoning})
    return samples


def _content_grams(text):
    """剔除虚词字符后的实质 bigram，避免「为什么」造成泛化误命中。"""
    core = "".join(ch for ch in str(text or "") if ch not in _STOP_CHARS)
    return set(core[i:i + 2] for i in range(len(core) - 1))


def find_similar_cot(query, samples=None, top_k=1, min_overlap=2):
    """按实质内容 bigram 找最相关的样本（离线分析用）。

    门槛：至少 2 个实质 bigram 重合，且占较短一方的 60% 以上；
    这样「为什么1+1=2」不会再误命中「为什么列表推导式比循环慢」。
    """
    if samples is None:
        samples = load_cot_samples()
    if not samples or not query:
        return []
    query_grams = _content_grams(query)
    if not query_grams:
        return []
    scored = []
    for item in samples:
        grams = _content_grams(item["q"])
        if not grams:
            continue
        overlap = len(query_grams & grams)
        ratio = overlap / min(len(query_grams), len(grams))
        if overlap >= min_overlap and ratio >= 0.6:
            scored.append((ratio, overlap, item))
    scored.sort(key=lambda triple: (triple[0], triple[1]), reverse=True)
    return [item for _, _, item in scored[:top_k]]


def _render_step(step, detail):
    """把一个真实 trace 步骤渲染成第一人称独白。"""
    templates = _STEP_MONOLOGUE.get(step)
    if templates:
        return templates[0].format(detail)
    return f"嗯，{step}：{detail}"


def build_monologue(query, trace, samples=None):
    """把真实 trace 渲染成中文第一人称独白，返回字符串。

    ``samples`` 参数保留是为了兼容旧调用方，但**不再被读取**：
    思考链只展示本次推理真实走过的步骤，绝不插入外部原文。
    """
    lines = []
    question_type = "事实"
    for step, detail in trace:
        if step == "理解" and "问题类型：" in detail:
            question_type = detail.split("问题类型：", 1)[1].split("（", 1)[0].strip()
            break
    lines.append(_OPENERS.get(question_type, _OPENERS["开放"]))

    for step, detail in trace:
        lines.append(_render_step(step, detail))
    return "\n".join(lines)


def format_monologue(query, trace):
    """便捷函数：直接拿到可打印的中文自言自语文本。"""
    return build_monologue(query, trace)
