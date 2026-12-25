"""思维链推理：理解 → 拆解 → 检索 → 筛选 → 综合作答。

算式是例外：识别为算术表达式时直接计算，不检索、也不交给小模型。
这不是大模型式的"涌现推理"，而是显式的、可查看的流程：
1. 识别问题类型（定义 / 事实 / 比较 / 原因 / 开放）；
2. 生成 1~3 条检索词（原问题、补上疑问词、去掉停用词）；
3. 用 WebSearch 取回证据，按与问题的字符 bigram 重合度打分；
4. 从高分证据中抽取最接近问题的句子作为答案；
5. 全程记录轨迹，用户可以看到每一步做了什么。

任何一步失败都降级：网络不可用 → 用离线知识库；证据质量低 → 如实说明。
"""

import ast
import math
import operator
import re
import unicodedata
import urllib.parse

from .data import (
    KnowledgeRetriever, _bigrams, chitchat_reply, common_sense_answer,
    greeting_reply, is_chitchat, is_latin_heavy,
)
from .web import fetch_url, web_search

_STOPWORDS = (
    "请问", "一下", "帮我", "告诉", "我想", "知道", "这个", "那个",
    "什么", "怎么", "为什么", "能不能", "可不可以", "请教", "给我",
)
_QUESTION_SUFFIX = ("吗", "呢", "吧", "啊")
_MAX_EVIDENCE_CHARS = 220

# 轻量同义词表：只做检索词扩展，不假装理解语义
_SYNONYMS = {
    "python": "Python 编程 语言",
    "怎样": "方法 步骤",
    "怎么": "方法 步骤",
    "如何": "方法 步骤",
    "为什么": "原因",
    "多少": "数量 价格",
    "几": "数量",
    "哪里": "地点",
    "何时": "时间",
    "定义": "定义 介绍",
    "是什么": "定义 介绍",
}
# 可信来源加权；只是启发式，不保证内容正确
_TRUSTED_HOSTS = (
    "baike.baidu.com", "wikipedia.org", "gov.cn", "edu.cn", "org.cn",
    "github.com", "docs.python.org", "developer.mozilla.org", "zhihu.com",
)
_LOW_TRUST_HOSTS = ("wenku.baidu.com", "csdn.net", "baijiahao.baidu.com")
_TITLE_SUFFIX = re.compile(r"[_\-—|].*$")
_NON_WORD = re.compile(r"[\s，,。.！!？?（）()《》「」\"'’‘:：]+")
_URL_RE = re.compile(r"https?://[^\s<>\"'，。！？、）】》]+", re.I)


# ---------------------------------------------------------------------------
# 算式直接计算：AST 白名单解析，不 eval 任意输入
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_FUNCS = {
    "abs": abs, "round": round, "sqrt": math.sqrt, "pow": math.pow,
    "min": min, "max": max, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "floor": math.floor, "ceil": math.ceil,
}
_MATH_CONSTANTS = {"pi": math.pi, "e": math.e}
_CALC_PREFIXES = ("帮我算一下", "帮我算算", "算一下", "算算", "计算一下", "计算", "算")
_CALC_SUFFIXES = (
    "等于多少", "是多少", "结果是多少", "结果是什么", "等于几",
    "是什么", "等于", "=?", "？", "?", "。", ".",
)
_CALC_ALLOWED = re.compile(r"^[0-9a-zA-Z\s+\-*/().,%]+$")
_DATE_LIKE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$")
_MAX_EXPR_CHARS = 200
_MAX_EXPONENT = 1000
_MAX_ABS_VALUE = 1e100


class _CalcError(ValueError):
    """算式里有可解释的限制或错误，消息直接展示给用户。"""


def _normalize_expression(text):
    """统一全角/常见数学符号，再交给 AST 解析。"""
    value = unicodedata.normalize("NFKC", (text or "").strip())
    for old, new in (("×", "*"), ("÷", "/"), ("−", "-"), ("–", "-"),
                     ("—", "-"), ("·", "*"), ("＾", "^")):
        value = value.replace(old, new)
    return value.replace("^", "**")


def extract_expression(text):
    """剥掉「算一下 / 等于多少」等包装，返回纯算式；非算式返回空串。"""
    value = _normalize_expression(text)
    changed = True
    while changed:
        changed = False
        for prefix in _CALC_PREFIXES:
            if value.startswith(prefix):
                value = value[len(prefix):].strip()
                changed = True
                break
        for suffix in _CALC_SUFFIXES:
            if value.endswith(suffix):
                value = value[:-len(suffix)].strip()
                changed = True
                break
    return value


def _eval_calc_node(node):
    """只递归计算白名单 AST 节点，其它节点一律拒绝。"""
    if isinstance(node, ast.Expression):
        return _eval_calc_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _CalcError("只支持数字")
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_calc_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_calc_node(node.left)
        right = _eval_calc_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise _CalcError("指数太大")
        result = _BIN_OPS[type(node.op)](left, right)
        if isinstance(result, complex):
            raise _CalcError("不支持复数结果")
        if isinstance(result, (int, float)) and abs(result) > _MAX_ABS_VALUE:
            raise _CalcError("结果太大")
        return result
    if isinstance(node, ast.Call):
        if (not isinstance(node.func, ast.Name) or node.func.id not in _MATH_FUNCS
                or node.keywords):
            raise _CalcError("不支持这个函数")
        return _MATH_FUNCS[node.func.id](*[_eval_calc_node(arg) for arg in node.args])
    if isinstance(node, ast.Name) and node.id in _MATH_CONSTANTS:
        return _MATH_CONSTANTS[node.id]
    raise _CalcError("只支持四则运算和常见函数")


def _format_calc_result(value):
    if isinstance(value, int):
        result = value
    else:
        if not math.isfinite(value):
            raise _CalcError("结果不是有限数字")
        result = int(round(value)) if abs(value - round(value)) < 1e-12 else value
    return str(result) if isinstance(result, int) else f"{result:.12g}"


def try_calculate(text):
    """返回 ``(答案, 算式, 错误)``；不是算式时三者都是 None。

    ``错误`` 是给人看的中文说明（如「除数不能为 0」），此时 ``答案`` 为 None。
    """
    expression = extract_expression(text)
    if not expression or len(expression) > _MAX_EXPR_CHARS:
        return None, None, None
    if not _CALC_ALLOWED.match(expression) or _DATE_LIKE.match(expression):
        return None, None, None
    if not re.search(r"\d", expression) or not re.search(r"[+\-*/%(]", expression):
        return None, None, None
    try:
        value = _eval_calc_node(ast.parse(expression, mode="eval"))
        return _format_calc_result(value), expression, None
    except _CalcError as exc:
        return None, expression, str(exc)
    except ZeroDivisionError:
        return None, expression, "除数不能为 0"
    except OverflowError:
        return None, expression, "数值太大"
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None, expression, "算式格式不对或含有不支持的写法"


def _title_key(text):
    """把标题归一成可比较的关键词，用于识别「整句查询只命中同名标题」。"""
    return _NON_WORD.sub("", _TITLE_SUFFIX.sub("", text or ""))


# 承接句识别：只有「它多少钱」「那个呢」这类没有具体主语的问法才需要带上下文。
# 「素数是什么」「这个项目是用于啥用的?」自带主语，即使含「这个」也不是承接句。
_PRONOUNS = ("前者", "后者", "这个", "那个", "这些", "那些",
             "它", "他", "她", "这", "那", "其", "此")
_QUESTION_WORDS = (
    "多少钱", "是什么", "什么是", "什么叫", "为什么", "怎么样",
    "怎么", "如何", "哪里", "哪儿", "何时", "多少", "几",
    "吗", "呢", "吧", "啊",
)


def is_followup(query):
    """当前问题是否依赖上一轮上下文（去掉疑问词后只剩代词）。"""
    core = (query or "").strip()
    if not core:
        return False
    for word in _QUESTION_WORDS:
        core = core.replace(word, " ")
    core = re.sub(r"[\s?？!！,，。、~～]+", "", core)
    if not core:
        return False
    for word in _PRONOUNS:
        core = core.replace(word, "")
    return core == ""


def build_context_query(query, context=""):
    """把上一轮的**问题**带到检索词里，只用于「它多少钱」这类承接句。

    绝不把上一轮答案拼进检索词：答案里带来源标注和整套措辞，
    会把下一轮检索带偏（问「素数是什么」却搜出上一轮的对数定义）。
    """
    value = (query or "").strip()
    if not context or not is_followup(value):
        return value
    lines = [line.strip() for line in str(context).splitlines() if line.strip()]
    # 只认「问:」行；没有标记的历史宁可不合并，也不拿答案去猜。
    questions = [re.sub(r"^问:", "", line) for line in lines if line.startswith("问:")]
    if not questions:
        return value
    tail = " ".join(questions[-2:]).strip()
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


def _expansion_terms(text):
    """按轻量同义词表给出扩展词，只用于补充检索，不改写原问题。"""
    lower = (text or "").lower()
    terms = []
    for token, expansion in _SYNONYMS.items():
        if token in lower and expansion not in terms:
            terms.append(expansion)
    return terms


def build_search_queries(query, question_type=None):
    """把一个问题拆成多条检索词：原句 + 关键词 + 同义词 + 类型补充。"""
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

    # 同义词扩展：把「怎么」补成「方法 步骤」这类，提升召回
    expanded = _expansion_terms(text)
    if expanded:
        candidate = re.sub(r"\s+", " ", f"{keywords or text} {' '.join(expanded[:2])}").strip()
        if candidate != text and candidate not in queries and len(candidate) <= 60:
            queries.append(candidate)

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


def _source_trust(url):
    """来源可信度启发式：只用于排序，不保证内容正确。"""
    host = urllib.parse.urlparse(url or "").netloc.lower()
    if any(domain in host for domain in _TRUSTED_HOSTS):
        return 0.3
    if any(domain in host for domain in _LOW_TRUST_HOSTS):
        return -0.15
    return 0.0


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
    # 用户在 system / instruction 里注入的背景，作为可信来源参与排序
    injected_bonus = 0.5 if evidence.get("source") == "instruction" else 0.0
    user_url_bonus = 0.3 if evidence.get("source") == "url" else 0.0
    return ((overlap + title_bonus) / max(len(question_grams), 1)
            + offline_bonus + injected_bonus + user_url_bonus
            + _source_trust(evidence.get("url", "")))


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


def _decode_text(value):
    """把 Bing 偶尔返回的百分号编码文本还原成中文。"""
    text = value or ""
    return urllib.parse.unquote(text) if "%" in text else text


def _format_source(url, max_chars=60):
    """来源只显示域名 + 路径尾部，不再把整条编码 URL 打出来。"""
    text = urllib.parse.unquote(url or "")
    if not text:
        return ""
    parsed = urllib.parse.urlparse(text)
    path = parsed.path.rstrip("/")
    display = parsed.netloc + (path[-40:] if path else "")
    return (display or text)[:max_chars]


def extract_answer(query, evidence):
    """从证据里挑一句最贴近问题的句子作为答案。

    排序优先考虑：① 不是标题/目录句；② 定义句式；③ 与问题的重合度。
    """
    question_grams = _bigrams(query)
    candidates = []
    for item in evidence:
        # 离线知识库 / 用户注入的背景本身就是完整可信的回答，不做逐句切分，
        # 避免「只依赖 NumPy…」这类承接句因不含问题关键词被判 0 分。
        if item.get("source") in ("offline", "instruction"):
            answer = item.get("snippet", "").strip()
            if answer:
                # 用户明确注入的背景优先级最高，不能被 bigram 蹭到的领域条目压下去
                base = 5.0 if item.get("source") == "instruction" else 2.0
                candidates.append((base, answer, ""))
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
    source = _format_source(url)
    return f"{sentence}（来源：{source}）" if source else sentence


def reason(query, web_searcher=web_search, max_evidence=5, use_web=True,
           context=None, url_fetcher=fetch_url, instruction=None):
    """执行思维链，返回 ``(answer, trace)``。

    ``trace`` 是 ``[("步骤名", "说明"), ...]``，便于窗口里逐行展示。
    ``web_searcher`` / ``url_fetcher`` 可注入，便于测试时离线替身；``context``
    是最近对话文本，用于把「它多少钱」这类承接句补成可检索的问题；
    ``instruction`` 是 system/用户注入的提示词，其中实质内容会作为
    「用户提供的背景」高权重证据参与作答。
    """
    from .prompt import inject_into_evidence, injection_relevant, parse_instruction

    query = (query or "").strip()
    trace = []
    if not query:
        return "", trace

    # 算式不检索、不生成：直接算出结果，轨迹里如实标注。
    calc_answer, expression, calc_error = try_calculate(query)
    if expression:
        result = calc_error or f"{expression} = {calc_answer}"
        trace.append(("理解", f"识别为算式：{expression}"))
        trace.append(("计算", result))
        return result, trace

    if is_chitchat(query):
        # 闲聊不该走事实检索，但必须给出得体回复；旧实现返回空串，
        # 被 API 层替换成「没有找到可靠证据」，导致「你好」直接翻车。
        reply = chitchat_reply(query) or "你好呀有什么可以帮你的吗"
        trace.append(("理解", "识别为闲聊/情感句，不做检索"))
        trace.append(("综合", reply))
        return reply, trace

    # 1. 理解问题
    question_type = classify_question(query)
    # 内置常识兜底：Web 对这类高频常识问法召回很差，来源要如实标注。
    common = common_sense_answer(query)
    if common:
        trace.append(("理解", f"问题类型：{question_type}（内置常识命中）"))
        trace.append(("检索", "内置常识命中，跳过 Web"))
        trace.append(("综合", "引用 内置常识"))
        return common, trace

    # 纯英文输入是中文字符级模型的分布外：Web 检索容易从无关网页里
    # 捞出「You're welcome」这类拼凑句子，答非所问。放在内置常识之后，
    # 让英文身份问法（what's your name）先命中再拦截。寒暄给中文对应句，
    # 其余英文问题直接说明只支持中文，不让检索链继续跑。
    greeting = greeting_reply(query)
    if greeting:
        trace.append(("理解", "识别为英文寒暄，直接回复"))
        return greeting, trace
    if is_latin_heavy(query):
        trace.append(("理解", "纯英文输入，超出中文模型能力范围"))
        return "我主要用中文对话。请用中文提问，或问我这个项目本身的问题。", trace

    effective_query = build_context_query(query, context)
    if effective_query != query:
        trace.append(("理解", f"问题类型：{question_type}（已带入对话上下文）"))
    else:
        trace.append(("理解", f"问题类型：{question_type}"))

    # 用户给的 URL：先按安全规则读取，作为高权重证据。URL 本身不当检索词。
    evidence = []
    # system / instruction 注入的背景：作为高权重证据参与作答（提示词注入）
    if instruction:
        parsed = parse_instruction(instruction)
        if parsed["knowledge"] and injection_relevant(query, parsed["knowledge"]):
            evidence = inject_into_evidence(evidence, instruction)
            trace.append(("理解", "已注入用户提供的背景知识"))
    url_match = _URL_RE.search(query)
    if url_match and url_fetcher is not None:
        target = url_match.group(0)
        try:
            page = url_fetcher(target)
        except ValueError as exc:
            trace.append(("理解", f"用户 URL 被拒绝：{exc}"))
            return "", trace
        except Exception as exc:
            trace.append(("理解", f"用户 URL 读取失败：{type(exc).__name__}"))
            return "", trace
        trace.append(("检索", f"用户 URL 已读取：{page['title'] or '（无标题）'}"))
        evidence.append({"title": page["title"] or "用户提供的网页",
                         "snippet": page["text"], "url": page["url"],
                         "source": "url"})
        search_query_base = _URL_RE.sub(" ", effective_query).strip() or effective_query
        if not search_query_base:
            summary = page["text"][:600] or page["title"]
            trace.append(("综合", f"引用 {page['title'] or '用户提供的网页'}"))
            return summary, trace
    else:
        search_query_base = effective_query

    # 2. 拆解检索词
    queries = build_search_queries(search_query_base, question_type)
    trace.append(("拆解", "检索词：" + " / ".join(queries)))

    # 3. 检索证据（先离线知识库，再 Web）
    offline = KnowledgeRetriever().retrieve(search_query_base, top_k=2)
    accepted = 0
    # 用去掉疑问词后的实质词做门槛，避免「是什么」这类通用词蹭到
    # CrossWOZ 的酒店/餐厅条目（如「量子计算是什么」→「高档型酒店」）。
    keywords = queries[1] if len(queries) > 1 else search_query_base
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
                evidence.extend({
                    "title": _decode_text(item.get("title", "")),
                    "snippet": _decode_text(item.get("snippet", "")),
                    "url": urllib.parse.unquote(item.get("url", "")),
                    "source": item.get("source", "web"),
                } for item in results)
            if len(evidence) >= max_evidence * 2:
                break

    if not evidence:
        trace.append(("检索", "没有找到任何证据"))
        return "", trace

    # 4. 筛选与证据打分
    scored = [(score_evidence(search_query_base, item), item) for item in evidence]
    scored = [(score, item) for score, item in scored if score > 0.01]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = [item for _, item in scored[:max_evidence]]
    if not top:
        trace.append(("筛选", "证据相关度太低，放弃作答"))
        return "", trace
    # 整句只命中同名网页标题（如「星际穿越」→ 百科词条）不算回答；
    # 离线知识库的「标题」就是问题本身，用户给的网页同理，不能误杀。
    query_key = _title_key(query)
    title_echoes = [item for item in top
                    if item.get("source") not in ("offline", "url", "instruction")
                    and _title_key(item.get("title", "")) == query_key]
    if query_key and question_type == "开放" and title_echoes and len(title_echoes) == len(top):
        trace.append(("筛选", "只命中同名标题，不像真实问题，放弃作答"))
        return "", trace
    trace.append(("筛选", f"保留 {len(top)} 条，最高相关度 {scored[0][0]:.2f}"))

    # 5. 综合作答
    answer = extract_answer(search_query_base, top)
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
