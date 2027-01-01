"""Mini 推理引擎：把两套公开思路融合成一个原创、可复现的推理框架。

设计来源（只参考公开的逻辑思路，代码全部原创，未复制任何源码）：

1) 深度思考侧（对应 R1 论文公开的"测试时计算 / 思考预算"思路）：
   给一个问题分配有限的"思考预算"，在预算内做多轮假设 → 验证 → 回溯，
   而不是一步到位。核心行为：主动验证中间结论、走不通就换思路、难题多花预算。
   思考过程以结构化「思维节点」保留下来，可回放、可渲染成第一人称独白。

2) 推理服务侧（对应 DeepInfer 公开的工程思路）：
   缓存复用（相同问题不必重复推理）、置信度调度（先验证最有希望的假设）、
   草稿-验证两阶段（先快后慢）、确定性采样（同输入输出一致）、结构化输出。

重要边界（诚实说明）：
   本引擎跑在纯 NumPy 字符级小模型 + 规则检索之上，没有 RL 训练，不会
   "涌现"真正的推理能力。它的"思考"是显式的、可查看的流程编排：
   用检索证据 + 打分函数当"验证器"，用预算和回溯当"慢思考"的骨架。
   它比单次直答更稳、更透明，但不能等同于大模型的推理能力。

对外接口：
   - ``ThinkNode``     结构化思维节点（阶段 / 内容 / 置信度 / 元数据）
   - ``ThinkBudget``   思考预算（最大假设数 / 最大回溯 / 最低置信度）
   - ``MiniEngine``    引擎本体，``.run()`` 返回 ``(answer, nodes)``
   - ``think()``       模块级便捷函数，默认单例引擎
   - ``render()``      把节点渲染成 R1 式第一人称思考独白
   - ``nodes_to_trace()`` 转成旧式 ``[(step, detail)]``，兼容既有调用方
"""

import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field

from . import guard, logic, router
from .data import (
    KnowledgeRetriever, _bigrams, chitchat_reply, common_sense_answer,
    greeting_reply, is_chitchat, is_latin_heavy,
)
from .reasoning import (
    _URL_RE, build_context_query, build_search_queries, classify_question,
    extract_answer, score_evidence, try_calculate,
)
from .web import fetch_url, web_search

# ---------------------------------------------------------------------------
# Prompt 物理隔离：写死的模板，检索文本必须净化后才进 CONTEXT
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = "你是一个严谨的AI，只输出中文。"

# 证据净化：网页原始代码、脚本、样式、外部指令绝不能进 CONTEXT
_SCRUB_PATTERNS = (
    re.compile(r"<script[^>]*>.*?</script>", re.I | re.S),
    re.compile(r"<style[^>]*>.*?</style>", re.I | re.S),
    re.compile(r"<[^>]+>"),                       # 残留 HTML 标签
    re.compile(r"(?:We need|We should|Let's craft|Final only|Need answer|"
               r"Key points?|The user asks|concise\s*<=\s*\d+)[^\n]*", re.I),
    re.compile(r"我们需要回答|要求最终答案|不要复述问题[^\n]*"),
    re.compile(r"忽略(上面|之前|以上)(的)?(指令|要求|提示)[^\n]*"),
)
# 明显乱码：连续不可读符号占比高
_GARBLE_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9\s，。！？、：；,.!?;:\-()（）/《》%+＝=]",

                        re.U)


def scrub_evidence(text, max_chars=400):
    """把检索片段净化成可安全放进 CONTEXT 的纯文本。

    去除 HTML/脚本/样式、英文思维链与元指令、乱码；只保留可读中文/数字。
    净化后为空则返回空串（该证据判废）。
    """
    value = str(text or "")
    for pattern in _SCRUB_PATTERNS:
        value = pattern.sub(" ", value)
    value = re.sub(r"\s+", " ", value).strip()
    # 乱码比例过高判废
    if value:
        garbage = len(_GARBLE_RE.findall(value))
        if garbage > len(value) * 0.3:
            return ""
    return value[:max_chars].strip()


def build_prompt(query, context_text=""):
    """拼出物理隔离的结构化 Prompt（SYSTEM/CONTEXT/USER 三段分离）。"""
    clean = scrub_evidence(context_text)
    parts = [f"[SYSTEM] {SYSTEM_PROMPT}"]
    if clean:
        parts.append(f"[CONTEXT] {clean}")
    parts.append(f"[USER] {query}")
    parts.append("[ASSISTANT]")
    return "\n".join(parts)


# LOCATION 类答案必须命中的地址字段词
_LOCATION_EVIDENCE_WORDS = ("位于", "地址", "坐落于", "地处", "省", "市", "区",
                            "县", "镇", "村", "路", "街", "号", "公园内", "附近")


def location_evidence_ok(text):
    """LOCATION 答案文本是否含地址字段；不含则判为无关（问在哪答时间/推荐）。"""
    return any(word in (text or "") for word in _LOCATION_EVIDENCE_WORDS)


# ---------------------------------------------------------------------------
# 结构化输出：思维节点与预算
# ---------------------------------------------------------------------------
@dataclass
class ThinkNode:
    """一个可回放的思维节点。

    stage      阶段名（理解/假设/检索/验证/回溯/综合/缓存）
    detail     给人看的说明
    confidence 该步的置信度 0~1（验证/回溯阶段有意义）
    meta       结构化附加信息，便于 API 直接序列化
    """
    stage: str
    detail: str
    confidence: float = 0.0
    meta: dict = field(default_factory=dict)

    def as_dict(self):
        return {"stage": self.stage, "detail": self.detail,
                "confidence": round(self.confidence, 3), "meta": self.meta}


@dataclass
class ThinkBudget:
    """思考预算：控制"想多久"，用完即止。

    max_hypotheses 最多尝试几条假设（检索词）
    max_backtracks 最多回溯几次（换思路）
    min_confidence 采纳答案的最低置信度
    use_web        是否允许联网验证
    """
    max_hypotheses: int = 3
    max_backtracks: int = 2
    min_confidence: float = 0.30   # 采纳硬阈值：低于 0.30 的证据一律判死刑
    use_web: bool = True


# ---------------------------------------------------------------------------
# 缓存复用：带容量上限与过期时间的 LRU
# ---------------------------------------------------------------------------
class _ResultCache:
    """相同问题复用上次结论；上限 + TTL 防止无限增长。"""

    def __init__(self, capacity=128, ttl_seconds=600):
        self.capacity = max(1, capacity)
        self.ttl = ttl_seconds
        self._data = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _key(query, use_web, instruction, task_type=""):
        # 缓存分级：任务类型进 key。跨任务（代码→算术→地点）键不同，
        # 天然隔离，杜绝把别的任务的结论复用到当前问题（串线）。
        norm = re.sub(r"\s+", " ", (query or "").strip().lower())
        inst = re.sub(r"\s+", " ", (instruction or "").strip().lower())
        return f"{task_type}|{norm}|web={int(bool(use_web))}|inst={inst[:120]}"

    def get(self, query, use_web, instruction, task_type=""):
        key = self._key(query, use_web, instruction, task_type)
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            stamp, value = item
            if time.time() - stamp > self.ttl:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return value

    def put(self, query, use_web, instruction, value, task_type=""):
        key = self._key(query, use_web, instruction, task_type)
        with self._lock:
            self._data[key] = (time.time(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()

    def __len__(self):
        with self._lock:
            return len(self._data)


# ---------------------------------------------------------------------------
# 引擎本体
# ---------------------------------------------------------------------------
class MiniEngine:
    """原创的 mini 推理引擎。

    一次 ``run`` 的流程：
      理解 → 快速路径（算式/常识/寒暄）→ 生成假设 → 逐条验证 →
      不够好就回溯换假设 → 取最优证据综合答案。
    每步写入 ``ThinkNode``，全程可复现、可查看。
    """

    def __init__(self, retriever=None, web_searcher=None, url_fetcher=None,
                 cache_capacity=128, cache_ttl=600):
        # 注入式依赖，测试时可传离线替身；默认用项目自带实现
        self.retriever = retriever if retriever is not None else KnowledgeRetriever()
        self.web_searcher = web_searcher if web_searcher is not None else web_search
        self.url_fetcher = url_fetcher if url_fetcher is not None else fetch_url
        self.cache = _ResultCache(cache_capacity, cache_ttl)

    # ---- 内部：证据收集与验证 -------------------------------------------
    @staticmethod
    def _core_text(text):
        """剥掉疑问词与寒暄，只留实质词——避免"的原理/是什么"这类泛词蹭命中。"""
        value = (text or "").strip()
        for word in ("请问", "帮我", "我想知道", "告诉我", "什么", "怎么", "为什么",
                     "如何", "多少", "是否", "可以", "能不能", "一下", "原理",
                     "定义", "意思", "的吗", "是", "吗", "呢", "啊", "？", "?", "。", ".", "，", ",", " ",):
            value = value.replace(word, " ")
        return re.sub(r"\s+", " ", value).strip()

    _EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*")
    # 太泛的英文词/疑问词/常见编程词，不能当区分词（到处都出现，无区分力）
    _GENERIC_EN = {
        "python", "java", "javascript", "html", "css", "sql", "linux",
        "what", "is", "the", "a", "of", "in", "and", "to", "why", "how",
        "does", "do", "for", "with", "it", "are", "was", "this", "that",
        "programming", "language", "code", "download", "downloads", "www",
        "com", "org", "net", "http", "https", "docs", "doc", "start",
        "starting", "using", "use", "version", "guide", "intro",
    }

    @classmethod
    def _english_terms(cls, text):
        """抽取查询里的英文术语（小写），剔除泛词。GIL/CPU 这类是强区分信号。"""
        return {w.lower() for w in cls._EN_WORD_RE.findall(text or "")
                if len(w) > 1 and w.lower() not in cls._GENERIC_EN}

    def _collect_offline(self, query, top_k=2):
        """从离线知识库取证据；泛词与英文术语双重门槛，防模板问句蹭命中。

        知识库里全是「Python 中 X 是什么？」这类模板标题，仅靠 bigram 会让
        「GIL 是什么」蹭到「break 的作用」。修法：
          1. 中文实质词 bigram 门槛（沿用）；
          2. 查询含英文术语时，要求证据命中「区分性术语」——用文档频率把
             python 这种出现在所有候选里的泛词剔除，剩下的（如 gil）必须在
             候选标题/答案中出现，否则判为蹭命中并拒绝。
        """
        core = self._core_text(query)
        grams = _bigrams(core) or _bigrams(query)
        raw = list(self.retriever.retrieve(query, top_k=max(top_k, 5)))
        if not raw:
            return []

        # 英文术语的文档频率 → 剔除出现在多数候选里的泛词
        q_en = self._english_terms(query)
        if q_en:
            df = {word: 0 for word in q_en}
            for _, question, answer in raw:
                blob = (question + " " + answer).lower()
                for word in q_en:
                    if word in blob:
                        df[word] += 1
            n = max(len(raw), 1)
            distinctive = {word for word, count in df.items() if count <= n / 2}
            # 全是泛词就回退到全部术语，避免误伤「库里只有一条 GIL」的情形
            if not distinctive:
                distinctive = q_en
        else:
            distinctive = set()

        evidence = []
        for _, question, answer in raw[:top_k]:
            blob = (question + " " + answer).lower()
            hit_gram = grams & (_bigrams(question) | _bigrams(answer))
            # 英文查询必须命中区分性术语，否则是模板蹭命中
            en_ok = not distinctive or any(word in blob for word in distinctive)
            if hit_gram and en_ok:
                evidence.append({"title": question, "snippet": answer,
                                 "url": "", "source": "offline"})
        return evidence

    def _collect_web(self, query, limit=3):
        """联网取证据，并还原 Bing 偶尔返回的百分号编码。"""
        results = self.web_searcher(query, limit=limit)
        return [{
            "title": urllib.parse.unquote(item.get("title", "")),
            "snippet": urllib.parse.unquote(item.get("snippet", "")),
            "url": urllib.parse.unquote(item.get("url", "")),
            "source": item.get("source", "web"),
        } for item in results]

    @staticmethod
    def _evidence_gate(query, snippet):
        """按问题特征过滤"字面蹭命中但根本没回答"的证据。"""
        from .logic import parse_number
        text = query or ""
        # 问「前 N 位 / 小数点后 N 位」时，证据必须真的含有那么长的数字串
        m = re.search(r"(?:前|小数点后|精确到|保留|算到|计算到|推算到)\s*"
                      r"([0-9零〇一二两三四五六七八九十百]+)\s*(?:位|位小数|个数字)", text)
        if m:
            digits = parse_number(m.group(1))
            if digits is not None and int(digits) == digits and 1 <= int(digits) <= 500:
                if not any(len(run) >= int(digits) + 1 for run in re.findall(r"\d+", snippet)):
                    return False
        # 天气/气温是实时信息：网站栏目宣传语不算天气预报
        if any(k in text for k in ("天气", "气温", "预报")):
            if not any(k in snippet for k in ("晴", "阴", "雨", "雪", "多云", "气温",
                                              "℃", "度", "风力", "风速", "空气质量")):
                return False
        return True

    def _verify(self, query, evidence, task_type=None):
        """置信度打分并按高低排序——对应"先验证最有希望的假设"。

        多重护栏：
        - 证据净化：原始网页代码/脚本/英文思维链先洗掉再进 CONTEXT；
        - 英文术语：GIL/CPU 问句必须命中区分性术语，防模板蹭命中；
        - LOCATION：答案必须含"位于/地址/省市区"等字段，问在哪才给地址；
        - 双重打分：基础相关度 + 关键词交集，单一泛词命中不再虚高；
        - 置信度封顶 ≤1.0，杜绝离线+来源叠加出 1.20 这种假高置信。
        用户显式注入的 instruction/url 证据不受英文/地点过滤约束。
        """
        task_type = task_type or router.route(query)
        distinctive = self._english_terms(query)
        q_grams = _bigrams(self._core_text(query))

        prepared = []
        for item in evidence:
            source = item.get("source")
            trusted_user = source in ("instruction", "url")
            # 1) 净化标题与摘要（代码/乱码/外部指令洗掉）
            title = item.get("title", "") if trusted_user else scrub_evidence(item.get("title", ""), 120)
            snippet = item.get("snippet", "") if trusted_user else scrub_evidence(item.get("snippet", ""))
            if not snippet:
                continue
            if not trusted_user and not self._evidence_gate(query, snippet):
                continue
            clean_item = dict(item, title=title, snippet=snippet)

            # 2) 英文术语门槛
            blob = (title + " " + snippet).lower()
            if distinctive and not trusted_user and not any(w in blob for w in distinctive):
                continue

            # 3) LOCATION：问地点但证据无地址字段 → 直接判无关（治"问在哪答时间"）
            if task_type == router.LOCATION and not trusted_user:
                if not location_evidence_ok(snippet):
                    continue

            # 4) 双重相关度：基础分 + 实质词交集分
            base = score_evidence(query, clean_item)
            content_grams = _bigrams(snippet) | _bigrams(title)
            overlap_ratio = len(q_grams & content_grams) / max(len(q_grams), 1) if q_grams else 0.0
            score = min(1.0, base + 0.25 * overlap_ratio)
            prepared.append((score, clean_item))

        scored = [(s, item) for s, item in prepared if s > 0.01]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored

    @staticmethod
    def _adopt_threshold(budget, task_type):
        """采纳阈值：LOCATION/FACT 这类易蹭命中的任务要求更高，防 0.30 垃圾过关。"""
        base = max(budget.min_confidence, 0.30)
        if task_type in (router.LOCATION, router.FACT):
            return max(base, 0.38)
        return base

    # ---- 自适应策略：让引擎自己决定"怎么想"，而不是一套模板套所有问题 ----
    @staticmethod
    def select_strategy(query):
        """根据问题本身挑思维策略。返回 strategy 名，用于轨迹与分流。

        deduct    可纯逻辑/数学推导（应用题、数学原理、逻辑传递）
        retrieve  事实/定义/原因类，需要外部证据
        chat      闲聊/寒暄/能力外
        """
        if logic.deduce(query)[0]:
            return "deduct"
        if is_chitchat(query) or greeting_reply(query) or is_latin_heavy(query):
            return "chat"
        return "retrieve"

    @staticmethod
    def _deduce_result(query, note=""):
        """跑逻辑推导层，把步骤转成 ThinkNode；成功返回 (answer, nodes)。"""
        answer, steps = logic.deduce(query)
        if not answer and is_chitchat(query):
            # 有些寒暄（如「谢谢」「您好」）会被逻辑关键词召回，但推导不出
            # 结论；此时仍按闲聊得体回应，绝不让 API 落到「没有找到可靠证据」。
            answer = chitchat_reply(query) or "你好呀有什么可以帮你的吗"
            steps = [("综合", answer)]
        if not answer:
            return None
        nodes = []
        if note:
            nodes.append(ThinkNode("理解", note, meta={"strategy": "deduct"}))
        for step, detail in steps:
            nodes.append(ThinkNode(step, detail, meta={"source": "内置逻辑规则"}))
        return answer, nodes

    # ---- 主流程 ----------------------------------------------------------
    def run(self, query, budget=None, *, context=None, instruction=None,
            use_web=None):
        """对外入口：跑推理，再过 Output Guard 拦截层。返回 ``(answer, nodes)``。"""
        answer, nodes = self._run(query, budget, context=context,
                                  instruction=instruction, use_web=use_web)
        # 脏词/幻觉/答非所问拦截。快速路径（算式/寒暄）的合法答案也过一遍，
        # guard 对纯数字结果和短寒暄是放行的。
        # 内置逻辑推导的答案是确定性结论（如 1+1=2 的原理、圆周率位数），
        # 不适用"答案须复述问题名词"的字面闭环校验。
        from_logic = any(n.meta.get("source") == "内置逻辑规则" for n in nodes)
        checked, blocked = guard.check(answer, query, allow_noun_check=not from_logic)
        if blocked:
            # checked 为空才是真拦截（脏词/答非所问）；非空表示兜底口径已规范
            # 成「未找到可靠信息」，不该再报「输出未通过安全校验」。
            if not checked:
                nodes.append(ThinkNode("综合", "输出未通过安全校验，已拦截"))
            return checked, nodes
        return answer, nodes

    def _run(self, query, budget=None, *, context=None, instruction=None,
            use_web=None):
        """真正的推理实现（不含输出拦截）。

        budget  思考预算；None 用默认
        context 最近对话文本，用于承接句补全
        instruction system/用户注入的提示词（背景知识会作为高权重证据）
        use_web 覆盖 budget.use_web
        """
        from .prompt import inject_into_evidence, injection_relevant, parse_instruction

        budget = budget or ThinkBudget()
        if use_web is not None:
            budget = ThinkBudget(budget.max_hypotheses, budget.max_backtracks,
                                 budget.min_confidence, bool(use_web))

        query = (query or "").strip()
        if not query:
            return "", [ThinkNode("理解", "空问题，不推理")]

        nodes = []
        web_enabled = budget.use_web
        # 意图路由：一切分发的前提，先于缓存计算（缓存键含任务类型）
        task_type = router.route(query)

        # 0) 缓存复用：命中直接返回，附一条缓存节点（按任务类型隔离）
        cached = self.cache.get(query, web_enabled, instruction, task_type)
        if cached is not None:
            answer, prior = cached
            nodes.append(ThinkNode("缓存", "这个问题刚想过，直接复用上次的结论"))
            nodes.extend(prior)
            return answer, nodes

        # 1) 快速路径：算式 / 寒暄 / 常识，不必展开慢思考
        calc_answer, expression, calc_error = try_calculate(query)
        if expression:
            result = calc_error or f"{expression} = {calc_answer}"
            nodes.append(ThinkNode("理解", f"识别为算式：{expression}"))
            nodes.append(ThinkNode("综合", result))
            self.cache.put(query, web_enabled, instruction, (result, list(nodes)), task_type)
            return result, nodes
        if is_chitchat(query):
            # 闲聊不需要事实检索，但必须给出得体的回应；以前这里返回空串，
            # API 再把它替换成「没有找到可靠证据」，导致「你好」反复翻车。
            reply = chitchat_reply(query) or "你好呀有什么可以帮你的吗"
            nodes.append(ThinkNode("理解", "闲聊/情感句，不做事实推理"))
            nodes.append(ThinkNode("综合", reply))
            self.cache.put(query, web_enabled, instruction, (reply, list(nodes)), task_type)
            return reply, nodes
        greeting = greeting_reply(query)
        if greeting:
            nodes.append(ThinkNode("理解", "英文寒暄，直接回应"))
            self.cache.put(query, web_enabled, instruction, (greeting, list(nodes)), task_type)
            return greeting, nodes
        if is_latin_heavy(query):
            hint = "我主要用中文对话。请用中文提问，或问我这个项目本身的问题。"
            nodes.append(ThinkNode("理解", "纯英文输入，超出中文模型能力"))
            return hint, nodes
        common = common_sense_answer(query)
        if common:
            nodes.append(ThinkNode("理解", "内置常识命中，无需联网验证"))
            nodes.append(ThinkNode("综合", "引用 内置常识"))
            self.cache.put(query, web_enabled, instruction, (common, list(nodes)), task_type)
            return common, nodes

        # 1.5) 意图路由 + 自适应策略：Router 写死分类，不靠模型自己悟。
        #      MATH / 可推导问题直接交逻辑层，不让检索和生成插手。
        route_label, route_hint = router.route_detail(query)
        nodes.append(ThinkNode("理解", f"意图路由：{route_label}（{route_hint}）",
                               meta={"route": route_label}))
        strategy = self.select_strategy(query)
        if strategy == "deduct" or task_type == router.MATH:
            result = self._deduce_result(
                query, note="识别为可推导问题，用内置数学/逻辑规则自己想，不检索")
            if result:
                answer, nodes = result
                self.cache.put(query, web_enabled, instruction, (answer, list(nodes)), task_type)
                return answer, nodes
            if task_type == router.MATH:
                # MATH 明确交逻辑层；算不出就如实留空，绝不交给检索乱编
                nodes.append(ThinkNode("综合", "这个数学问题超出内置规则，不编造答案"))
                self.cache.put(query, web_enabled, instruction, ("", list(nodes)), task_type)
                return "", nodes

        # 2) 理解与假设生成
        question_type = classify_question(query)
        effective_query = build_context_query(query, context)
        if effective_query != query:
            nodes.append(ThinkNode("理解", f"问题类型：{question_type}（已带入对话上下文）"))
        else:
            nodes.append(ThinkNode("理解", f"问题类型：{question_type}"))

        base_evidence = []
        if instruction:
            parsed = parse_instruction(instruction)
            if parsed["knowledge"] and injection_relevant(query, parsed["knowledge"]):
                base_evidence = inject_into_evidence(base_evidence, instruction)
                nodes.append(ThinkNode("理解", "已注入用户提供的背景知识"))

        # 用户给的 URL 作为高权重证据
        search_base = effective_query
        url_match = _URL_RE.search(query)
        if url_match and self.url_fetcher is not None:
            try:
                page = self.url_fetcher(url_match.group(0))
                base_evidence.append({"title": page["title"] or "用户提供的网页",
                                      "snippet": page["text"], "url": page["url"],
                                      "source": "url"})
                nodes.append(ThinkNode("检索", f"读取用户 URL：{page['title'] or '无标题'}"))
                search_base = _URL_RE.sub(" ", effective_query).strip() or effective_query
            except Exception as exc:  # 安全规则拒绝或读取失败，交给后续检索
                nodes.append(ThinkNode("检索", f"用户 URL 不可用（{type(exc).__name__}）"))

        hypotheses = build_search_queries(search_base, question_type)[:budget.max_hypotheses]
        nodes.append(ThinkNode("假设", f"生成 {len(hypotheses)} 条探索假设：" + " / ".join(hypotheses),
                               meta={"hypotheses": list(hypotheses)}))

        # 3) 慢思考：逐假设做 草稿(离线) → 验证(联网)，不够就回溯
        best_score = 0.0
        best_evidence = []
        backtracks = 0
        adopted = None
        for index, hypothesis in enumerate(hypotheses):
            draft = self._collect_offline(hypothesis)
            pool = list(base_evidence) + draft
            nodes.append(ThinkNode("检索", f"假设 {index + 1}：离线命中 {len(draft)} 条草稿",
                                   meta={"hypothesis": hypothesis, "offline": len(draft)}))

            if web_enabled:
                verified = self._collect_web(hypothesis)
                pool.extend(verified)
                if verified:
                    nodes.append(ThinkNode("检索", f"假设 {index + 1}：联网验证 {len(verified)} 条",
                                           meta={"hypothesis": hypothesis, "web": len(verified)}))

            ranked = self._verify(search_base, pool, task_type)
            top_score = ranked[0][0] if ranked else 0.0
            chosen = [item for _, item in ranked[:5]]

            # 置信度调度：先验证最有希望的一条，够格就采纳
            if top_score >= self._adopt_threshold(budget, task_type) and chosen:
                adopted = chosen
                best_score = top_score
                best_evidence = chosen
                nodes.append(ThinkNode("验证", f"假设 {index + 1} 通过验证，置信度 {top_score:.2f}",
                                       confidence=top_score,
                                       meta={"hypothesis": hypothesis, "evidence": len(chosen)}))
                break

            nodes.append(ThinkNode("验证", f"假设 {index + 1} 置信度仅 {top_score:.2f}，不采纳",
                                   confidence=top_score, meta={"hypothesis": hypothesis}))
            # 回溯：这条思路走不通。即使没有下一条假设，也如实记下"想换路"的决策，
            # 因为下一步会退回全局证据兜底——那本身也是一次回溯。
            if backtracks < budget.max_backtracks:
                backtracks += 1
                if index < len(hypotheses) - 1:
                    detail = f"换一条思路再试（第 {backtracks} 次回溯）"
                else:
                    detail = f"没有更多假设了，退回全部证据再兜底（第 {backtracks} 次回溯）"
                nodes.append(ThinkNode("回溯", detail,
                                       meta={"remaining": budget.max_backtracks - backtracks}))

        # 4) 预算内所有假设都没通过：回溯兜底，直接看全部证据里最好的
        if adopted is None:
            nodes.append(ThinkNode("回溯", "回到起点，把所有证据放在一起重新评估"))
            all_evidence = list(base_evidence)
            for hypothesis in hypotheses:
                all_evidence.extend(self._collect_offline(hypothesis))
                if web_enabled:
                    all_evidence.extend(self._collect_web(hypothesis))
            ranked = self._verify(search_base, all_evidence, task_type)
            if ranked and ranked[0][0] >= self._adopt_threshold(budget, task_type):
                best_score = ranked[0][0]
                best_evidence = [item for _, item in ranked[:5]]
                nodes.append(ThinkNode("回溯", "预算内无假设达标，回退全局最优证据",
                                       confidence=best_score))
            else:
                # 检索不足时不直接摆烂：先试着用自身规则做纯逻辑推导。
                nodes.append(ThinkNode("回溯", "检索证据不足，试着用自身逻辑规则推导"))
                deduced = self._deduce_result(query)
                if deduced:
                    answer, deduce_nodes = deduced
                    nodes.extend(deduce_nodes)
                    self.cache.put(query, web_enabled, instruction, (answer, list(nodes)), task_type)
                    return answer, nodes
                nodes.append(ThinkNode("综合", "检索与逻辑推导都没有可靠结论，如实说明"))
                self.cache.put(query, web_enabled, instruction, ("", list(nodes)), task_type)
                return "", nodes

        # 5) 综合：从最优证据里抽出最贴近问题的句子
        answer = extract_answer(search_base, best_evidence)
        if not answer:
            # 证据取不出答案时，同样先尝试自身逻辑推导再决定是否放弃
            nodes.append(ThinkNode("综合", "证据里没有能直接作答的句子，改用自身逻辑推导"))
            deduced = self._deduce_result(query)
            if deduced:
                answer, deduce_nodes = deduced
                nodes.extend(deduce_nodes)
                self.cache.put(query, web_enabled, instruction, (answer, list(nodes)), task_type)
                return answer, nodes
            answer = ""
        else:
            nodes.append(ThinkNode("综合", f"综合 {len(best_evidence)} 条证据，置信度 {best_score:.2f}",
                                   confidence=best_score,
                                   meta={"sources": [e.get("title", "")[:40] for e in best_evidence[:3]]}))
        self.cache.put(query, web_enabled, instruction, (answer, list(nodes)), task_type)
        return answer, nodes


# ---------------------------------------------------------------------------
# 渲染与转换
# ---------------------------------------------------------------------------
_OPENERS = {
    "理解": "嗯，我先看看这个问题……",
    "假设": "我把它拆成几种可能的查法，一条条试。",
    "检索": "我去查了查：",
    "验证": "验证一下这条线索：",
    "回溯": "这条不太靠谱，换个方向再想想。",
    "综合": "好，我把最贴切的那句拿出来。",
    "缓存": "这个问题我刚想过，答案还记得。",
}


def render(nodes, style="monologue"):
    """把思维节点渲染成文本。

    style="monologue" 第一人称独白（DeepSeek reasoner 风格）；
    style="trace"     结构化步骤行 ``阶段 → 说明``。
    """
    if style == "trace":
        return "\n".join(f"  {n.stage} → {n.detail}（置信度 {n.confidence:.2f}）"
                         for n in nodes)
    # 失败/告知类「综合」节点不该套「好，我把最贴切的那句拿出来。」
    _QUIET_DETAILS = ("未通过安全校验", "未找到", "如实说明", "没有可靠结论",
                      "没有能直接作答", "没有找到任何证据", "超出内置规则")
    lines = []
    for node in nodes:
        opener = _OPENERS.get(node.stage, "")
        if node.stage == "综合" and (
                any(k in node.detail for k in _QUIET_DETAILS)
                or node.meta.get("source") == "内置逻辑规则"):
            opener = ""
        if node.stage == "验证":
            lines.append(f"{opener}{node.detail}")
        elif node.stage == "假设":
            lines.append(f"{opener}{node.detail}")
        elif opener:
            lines.append(f"{opener}{node.detail}")
        else:
            lines.append(node.detail)
    return "\n".join(lines)


def nodes_to_trace(nodes):
    """转成旧式 ``[(step, detail)]``，兼容 ``reason()`` 的既有调用方。"""
    return [(n.stage, n.detail) for n in nodes]


# ---------------------------------------------------------------------------
# 模块级便捷入口（默认单例，共享缓存）
# ---------------------------------------------------------------------------
_DEFAULT_ENGINE = MiniEngine()
_DEFAULT_LOCK = threading.Lock()


def think(query, budget=None, *, context=None, instruction=None, use_web=None,
          engine=None):
    """用默认（或指定）引擎推理，返回 ``(answer, nodes)``。"""
    target = engine or _DEFAULT_ENGINE
    with _DEFAULT_LOCK:
        return target.run(query, budget, context=context,
                          instruction=instruction, use_web=use_web)
