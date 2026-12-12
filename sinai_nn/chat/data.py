"""对话语料、字符编码器、事实知识库与检索器。

语料来源分两部分：
1. 内置的几十句中文对话，保证「你好」这类日常接话稳定；
2. 由 prepare_crosswoz.py 从 CrossWOZ 转换出来的真实中文对话
   （data/crosswoz/crosswoz_corpus.txt），提供大规模对话训练数据。

外部文件不存在时会自动退回纯内置语料，不影响项目运行。
"""

import json
import os

import numpy as np

from ..paths import PROJECT_ROOT as _PROJECT_ROOT

PAD, BOS, EOS = 0, 1, 2
_CROSSWOZ_CORPUS_PATH = os.path.join(_PROJECT_ROOT, "data", "crosswoz", "crosswoz_corpus.txt")
_CROSSWOZ_KNOWLEDGE_PATH = os.path.join(_PROJECT_ROOT, "data", "crosswoz", "crosswoz_knowledge.json")
# CE 社区版：词表不写死在项目里，由社区通过 community/vocab.json 贡献
_COMMUNITY_VOCAB_PATH = os.path.join(_PROJECT_ROOT, "community", "vocab.json")

# 内置中文对话语料：字符级模型从这些句子里学「怎么接话」。
# 每行一句，训练时以 EOS 分隔；不依赖任何外部数据下载。
BASE_CORPUS = """
你好
你好呀有什么可以帮你的吗
早上好今天过得怎么样
还不错你呢
我也挺好谢谢你
最近在忙什么
在做一个从零开始写的神经网络项目
听起来很有意思具体做了什么
一个网络同时做回归和分类任务
手写反向传播不用任何框架
那很厉害你是怎么做到的
把梯度一层一层传回去然后更新参数
共享主干能学到通用特征
任务多了会不会互相干扰
有时候会所以用了任务权重来平衡
你觉得人工智能会取代人吗
我觉得它更像工具帮人做重复的事
能聊天吗
可以试试我刚学了点对话
你说得对
嗯嗯我明白了
这是什么意思
简单说就是让机器从数据里找规律
能举个例子吗
比如给一堆数字让它学会预测新的数字
训练要多久
看数据量和模型大小我这个很快
你叫什么名字
我叫SinAI是个手写神经网络
你会做什么
我会拟合函数和分类还能试着接话
有什么建议吗
先把基础打牢再往上加东西
一步一步来
对先把每一步算明白
讲讲注意力机制
它让每个位置按相关性去看其他位置
听起来像查字典
差不多权重高的多看看权重低的少看看
那反向传播呢
用链式法则把误差从后往前传
懂了一点
多写几遍就懂了
今天天气不错
是啊适合出去走走
你喜欢什么
我喜欢算矩阵
哈哈那很有意思
谢谢你的解答
不客气有问题再来问我
再见
再见下次聊
""".strip().splitlines()

# 事实知识库：问答对，负责「有依据地回答具体问题」。
BASE_KNOWLEDGE = [
    ("你是谁", "我是 SinAI，一个从零手写的神经网络项目，只用 NumPy，不用任何深度学习框架。"),
    ("你叫什么", "我叫 SinAI，是一个共享主干的多任务神经网络加字符级对话模型。"),
    ("能做什么", "我能同时做回归、二分类和三分类三个任务，还能用字符级 Transformer 试着接话。"),
    ("用了什么框架", "没有用任何深度学习框架。只依赖 NumPy，反向传播、注意力、优化器都是手写的。"),
    ("怎么训练", "在项目目录运行 python run.py train 训练多任务网络，运行 python chat.py train 训练对话模型。"),
    ("怎么聊天", "运行 python chat.py talk 进入交互对话，输入内容后回车，输入 quit 退出。"),
    ("模型有多少参数", "多任务网络有 11077 个参数；字符级 Transformer 大约十几万参数，取决于配置。"),
    ("什么是神经网络", "神经网络是由多层可训练参数组成的函数，通过数据学习模式，用来预测或生成。"),
    ("什么是反向传播", "反向传播用链式法则把损失对输出的梯度逐层传回前面的层，再用优化器更新参数。"),
    ("什么是注意力机制", "注意力让每个位置按相关性给上下文里的其他位置分配权重，再加权求和得到表示。"),
    ("什么是多任务学习", "多任务学习让一个模型同时学几个任务，共享主干学通用特征，各任务有独立输出头。"),
    ("互相干扰怎么办", "任务间可能互相干扰，可以调任务损失权重，或者给不同任务分配独立参数。"),
    ("怎么加第四个任务", "在数据里加新任务数据，修改 head_outputs 和损失函数列表，主干和训练器不用改。"),
    ("结果怎么样", "默认训练后回归 RMSE 约 0.12，二分类准确率约 95.8%，三分类准确率约 94.2%。"),
    ("能不能回答具体问题", "可以，我内置了一个小知识库，会先检索最相关的条目作为依据再回答。"),
    ("你有知识吗", "我有一个内置的小型知识库，加上从 CrossWOZ 转换出来的真实中文对话条目。"),
    ("你是什么模型", "我是 SinAI，字符级 Transformer 加知识库检索，全部只用 NumPy 手写。"),
    ("你能干什么", "我能聊天、按知识库回答事实问题，还能做回归和分类预测。"),
    ("语料从哪来", "除内置对话外，语料来自清华 CrossWOZ 中文对话数据集，用 prepare_crosswoz.py 转换。"),
    ("CrossWOZ是什么", "CrossWOZ 是清华发布的中文跨域任务型对话数据集，有 5012 段对话、8.4 万轮发言。"),
    ("用了多少语料", "内置对话 52 句，CrossWOZ 转换出 38767 组真实问答，合计约 7.8 万行训练语料。"),
    # 高频常识：这些问法在 CrossWOZ 酒店/景点语料上容易蹭到模板答案，内置条目优先命中。
    ("北京是中国的首都吗", "北京是中国的首都。"),
    ("中国的首都是哪里", "中国的首都是北京。"),
    ("中国的首都是什么", "中国的首都是北京。"),
    ("太阳从哪边升起", "太阳从东方升起，从西方落下。"),
    ("太阳从东方升起吗", "是的，太阳从东方升起，从西方落下。"),
    ("水的化学式是什么", "水的化学式是 H2O，由两个氢原子和一个氧原子组成。"),
    ("地球是什么形状", "地球是一个近似球形的天体，两极稍扁、赤道略鼓。"),
    ("一天有多少小时", "一天有 24 小时。"),
    ("一年有多少天", "一年通常有 365 天，闰年有 366 天。"),
    ("一周有几天", "一周有七天。"),
    ("光速是多少", "光速约为每秒 30 万公里，精确值是 299792458 米每秒。"),
    ("地球的卫星是什么", "地球的天然卫星是月球。"),
    ("牛顿第一定律是什么", "牛顿第一定律又称惯性定律：物体在不受外力时保持静止或匀速直线运动。"),
]


def _load_external_corpus():
    if not os.path.exists(_CROSSWOZ_CORPUS_PATH):
        return []
    with open(_CROSSWOZ_CORPUS_PATH, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _load_external_knowledge():
    if not os.path.exists(_CROSSWOZ_KNOWLEDGE_PATH):
        return []
    with open(_CROSSWOZ_KNOWLEDGE_PATH, encoding="utf-8") as handle:
        pairs = json.load(handle)
    # 「木星。」「皮肤。」这类短答是准确答案，不能因为字数少就丢掉。
    # 检索端的主题 bigram 门禁已经能挡住泛化蹭题，这里放宽到 2 字。
    return [tuple(pair) for pair in pairs if len(pair[1].strip()) >= 2]


EXTERNAL_CORPUS = _load_external_corpus()
EXTERNAL_KNOWLEDGE = _load_external_knowledge()

# 内置对话重复几次，保住「你好」这类项目自身的接话风格。
CORPUS = BASE_CORPUS * 12 + EXTERNAL_CORPUS
KNOWLEDGE = BASE_KNOWLEDGE + EXTERNAL_KNOWLEDGE

# 训练语料来源标记，供启动信息展示
CORPUS_SOURCES = {
    "内置对话": len(BASE_CORPUS) * 12,
    "CrossWOZ": len(EXTERNAL_CORPUS),
}


def load_community_vocab():
    """读取社区贡献的字符表；文件不存在时返回空列表（CE 版核心行为）。"""
    if not os.path.exists(_COMMUNITY_VOCAB_PATH):
        return []
    with open(_COMMUNITY_VOCAB_PATH, encoding="utf-8") as handle:
        payload = json.load(handle)
    chars = payload.get("chars", []) if isinstance(payload, dict) else payload
    return [char for char in chars if isinstance(char, str) and len(char) == 1]


class CharTokenizer:
    """字符级编码器：0=PAD, 1=BOS, 2=EOS，其余字符按出现顺序编号。

    CE 社区版会从 community/vocab.json 追加社区贡献的字符。
    """

    def __init__(self, texts):
        chars = sorted(set("".join(texts)) | set(load_community_vocab()))
        self.id2char = ["<pad>", "<bos>", "<eos>"] + chars
        self.char2id = {char: index for index, char in enumerate(self.id2char)}

    @property
    def vocab_size(self):
        return len(self.id2char)

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self.char2id[ch] for ch in text if ch in self.char2id]
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids):
        return "".join(self.id2char[i] for i in ids
                       if 0 <= i < len(self.id2char) and self.id2char[i] not in ("<pad>", "<bos>", "<eos>"))


def _bigrams(text):
    cleaned = "".join(ch for ch in text if not ch.isspace())
    return set(cleaned[i:i + 2] for i in range(len(cleaned) - 1)) or {cleaned}


# 「是什么 / 怎么样 / 多少」这类问法本身不带主题，只靠它们算相似度会让
# 「python是什么？」蹭到「车型是什么？」等 CrossWOZ 条目。打分仍保留
# 这些片段以维持原有分数，但要求查询与候选至少共享一个主题 bigram。
_GENERIC_QUESTION_GRAMS = {
    "是什", "什么", "么？", "么?", "怎么", "么样", "样？", "样?",
    "多少", "少？", "少?", "为什", "为何",
}


def _topic_bigrams(text):
    return _bigrams(text) - _GENERIC_QUESTION_GRAMS


class KnowledgeRetriever:
    """基于字符 bigram Jaccard 的轻量检索器，给问答提供知识来源。"""

    def __init__(self, pairs=KNOWLEDGE, threshold=0.16, prefer=BASE_KNOWLEDGE):
        # 预计算 bigram；同时记住哪些是内置条目，检索时让它们优先于外部数据
        preferred = set(prefer)
        self.entries = [(q, a, _bigrams(q + a), _bigrams(q),
                         _topic_bigrams(q + a), (q, a) in preferred)
                        for q, a in pairs]
        self.threshold = float(threshold)

    def retrieve(self, query, top_k=1):
        q_grams = _bigrams(query)
        if not q_grams:
            return []
        q_topic = _topic_bigrams(query)
        scored = []
        for question, answer, grams, question_grams, topic_grams, is_base in self.entries:
            # 主题门禁：问法相似但主题完全不同时不参与排名
            if q_topic and not (q_topic & topic_grams):
                continue
            inter = len(q_grams & grams)
            union = len(q_grams | grams)
            score = inter / union if union else 0.0
            # 问题文本命中额外加权，避免长答案稀释相似度
            score += 0.35 * len(q_grams & question_grams) / max(len(q_grams | question_grams), 1)
            scored.append((score, question, answer, is_base))
        scored.sort(key=lambda item: item[0], reverse=True)
        # 内置条目在前列才有资格"优先"：防止 CrossWOZ 模板相似度高时抢答，
        # 但不能让低分内置条目无条件压制高分外部条目（如蒸馏出的准确短答）。
        qualified = [item for item in scored if item[0] >= self.threshold]
        if not qualified:
            return []
        best_score = qualified[0][0]
        preferred = [item for item in qualified
                     if item[3] and item[0] >= best_score * 0.75]
        chosen = preferred or qualified
        return [(score, question, answer) for score, question, answer, _ in chosen[:top_k]]


def build_corpus_ids(tokenizer):
    """把语料编码成一条 id 序列，句与句之间插入 EOS。"""
    ids = []
    for line in CORPUS:
        ids.extend(tokenizer.encode(line, add_eos=True))
    return np.array(ids, dtype=np.int64)


_CORPUS_GRAMS = None
_CORPUS_TOPIC_GRAMS = None


def retrieve_chat_reply(query, threshold=0.12):
    """兜底接话：找语料里最相似的一句，返回它的下一句。"""
    global _CORPUS_GRAMS, _CORPUS_TOPIC_GRAMS
    if _CORPUS_GRAMS is None:
        _CORPUS_GRAMS = [_bigrams(line) for line in CORPUS]
        _CORPUS_TOPIC_GRAMS = [_topic_bigrams(line) for line in CORPUS]
    q_grams = _bigrams(query)
    q_topic = _topic_bigrams(query)
    best_score, best_index = 0.0, None
    for index, grams in enumerate(_CORPUS_GRAMS):
        # 与知识库一致：问法相似但主题无关时不参与兜底
        if q_topic and not (q_topic & _CORPUS_TOPIC_GRAMS[index]):
            continue
        union = len(q_grams | grams)
        score = len(q_grams & grams) / union if union else 0.0
        if score > best_score:
            best_score, best_index = score, index
    if best_score >= threshold and best_index is not None and best_index + 1 < len(CORPUS):
        candidate = CORPUS[best_index + 1]
        # 分类/推理题的答案是「体育」「是的」这类标签，检索到相似模板时
        # 返回的标签和当前问题往往无关，宁可不答也不要给错答案。
        label_question = any(key in query for key in
                             ("选项", "哪方面", "类别", "是不是", "真的", "假的", "答案"))
        if label_question and len(candidate) <= 6:
            return None
        return candidate
    return None


# 纯拉丁字母输入对这个中文字符级模型属于分布外：词表里虽然有少量英文字母，
# 但模型只学过中文任务型对话，会把 hello 这类输入接成酒店/餐厅名碎片。
SIMPLE_GREETINGS = {
    "hello": "你好呀有什么可以帮你的吗",
    "hi": "你好呀有什么可以帮你的吗",
    "hey": "你好呀有什么可以帮你的吗",
    "hello there": "你好呀有什么可以帮你的吗",
    "good morning": "早上好今天过得怎么样",
    "good night": "再见下次聊",
    "thanks": "不客气有问题再来问我",
    "thank you": "不客气有问题再来问我",
    "bye": "再见下次聊",
    "goodbye": "再见下次聊",
}

CJK_RANGE = ("\u4e00", "\u9fff")


def greeting_reply(query):
    """常见英文寒暄直接给中文对应句，不让分布外输入交给生成模型。"""
    key = (query or "").strip().lower().rstrip("!！.。?？~～ ")
    return SIMPLE_GREETINGS.get(key)


# 闲聊/情感句不是可检索的问题：/reason 遇到它们不该去搜同名电影/歌曲。
_CHITCHAT_HINTS = (
    "喜欢你", "爱你", "想你", "念你", "晚安", "拜拜", "再见",
    "谢谢", "感谢", "对不起", "抱歉", "辛苦了", "哈哈哈", "加油",
    "你好", "您好", "早上好", "下午好",
)
_QUESTION_HINTS = (
    "?", "？", "吗", "呢", "什么", "怎么", "为什么", "谁",
    "哪", "多少", "几", "如何", "是否", "定义", "原因", "区别",
)

CHITCHAT_REPLIES = {
    "你好": "你好呀有什么可以帮你的吗",
    "您好": "你好呀有什么可以帮你的吗",
    "早上好": "早上好今天过得怎么样",
    "下午好": "下午好有什么可以帮你的吗",
    "晚安": "晚安下次聊",
    "再见": "再见下次聊",
    "拜拜": "再见下次聊",
    "谢谢": "不客气有问题再来问我",
    "感谢": "不客气有问题再来问我",
    "对不起": "没关系有什么可以帮你的吗",
    "抱歉": "没关系有什么可以帮你的吗",
    "辛苦了": "不客气有问题再来问我",
    "我喜欢你": "谢谢你，不过我是按证据回答问题的小模型，换个问题试试吧",
    "我爱你": "谢谢你，不过我是按证据回答问题的小模型，换个问题试试吧",
    "我想你": "我只是一个命令行小模型，有问题随时问我吧",
}


def is_chitchat(text):
    """输入是否是闲聊/情感表达，而不是需要检索的问题。"""
    value = (text or "").strip().lower()
    if not value:
        return False
    if any(hint in value for hint in _QUESTION_HINTS):
        return False
    return any(hint in value for hint in _CHITCHAT_HINTS)


def chitchat_reply(query):
    """给常见闲聊句一个安全回复，避免交给小模型拼出不相关的话。"""
    key = (query or "").strip().lower().rstrip("!！.。?？~～ ")
    return CHITCHAT_REPLIES.get(key)


# 极小的内置常识集：Web 召回失败时兜底，明确标注来源，不伪装成检索证据。
# 这不是"通用知识库"，只是几个高频常识问法的示例，可按需扩充。
COMMON_SENSE = {
    "人有几个耳朵": "人有两个耳朵。",
    "人有几只耳朵": "人有两个耳朵。",
    "人有多少只耳朵": "人有两个耳朵。",
    "人有几个眼睛": "人有两个眼睛。",
    "一年有几个月": "一年有十二个月。",
    "一周有几天": "一周有七天。",
    # 编程高频问法的常见变体：bigram 检索对措辞敏感，精确表补漏
    "git怎么提交代码": '用 git add <文件> 暂存，再 git commit -m "说明" 提交。',
    "git如何提交代码": '用 git add <文件> 暂存，再 git commit -m "说明" 提交。',
    "git提交命令": 'git commit -m "提交说明"，提交前需先 git add 暂存。',
    "for循环怎么用": "Python 里写 for x in 可迭代对象: ，缩进块内是循环体。",
    "for循环如何遍历列表": "for x in [1,2,3]: 即可依次取出每个元素。",
    "python怎么定义函数": "用 def 函数名(参数): ，下一行缩进写函数体。",
    "如何定义函数": "Python 用 def 函数名(参数): 定义，函数体缩进。",
    "python中列表和字典的区别": "列表是有序序列用 []，字典是键值对用 {} 按 key 取值。",
    "什么是api": "API 是程序之间约定的接口，定义怎么调用某个服务的功能。",
    "html是什么": "HTML 是超文本标记语言，用标签描述网页结构。",
    "css是什么": "CSS 层叠样式表，用来控制网页的样式和布局。",
    "json是什么": "JSON 是一种轻量级数据交换格式，用键值对表示数据。",
    "python是什么": "Python 是一种简洁易读的编程语言，常用于数据分析、Web 开发和自动化。",
    "苹果是什么": "苹果是一种常见的水果，也是美国科技公司 Apple 的名称。",
    "变量是什么": "变量是程序中用来存储数据的名字，它的值可以改变。",
    "列表是什么": "列表是 Python 中按顺序保存一组元素的数据结构，用方括号表示。",
    "for循环是什么": "for 循环是编程语言里用来重复执行一段代码的语句。",
    "素数是什么": "素数（质数）是大于 1 的自然数，除了 1 和它本身外没有其他正因数，如 2、3、5、7。",
    "质数是什么": "素数（质数）是大于 1 的自然数，除了 1 和它本身外没有其他正因数，如 2、3、5、7。",
}

# 项目自我介绍：Web 搜「这个项目」只会返回通用项目管理词条，
# 用精确问法表直接回答，避免把这个项目答成别的东西。
_PROJECT_INTRO = ("SinAI 是一个从零用 Python/NumPy 写的神经网络项目，"
                  "字符级 Transformer 做中文对话，支持知识库检索、思维链推理和断点续训。")
_PROJECT_QUESTION_KEYS = (
    "这个项目是用于啥用的", "这个项目是干嘛用的", "这个项目是干什么的",
    "这个项目有什么用", "这个项目是做什么的", "这个项目是什么",
    "这个项目用于什么", "这个项目有什么功能", "这个项目能干什么",
    "sinai是什么", "sinai是干嘛的", "sinai项目是什么",
)


# 英文高频身份问法：直接给中文答案，避免纯英文问题被 Web 检索捞出无关句子。
_ENGLISH_IDENTITY = {
    "whatsyourname": "我叫 SinAI，是一个共享主干的多任务神经网络加字符级对话模型。",
    "whatisyourname": "我叫 SinAI，是一个共享主干的多任务神经网络加字符级对话模型。",
    "whoareyou": "我是 SinAI，一个从零手写的神经网络项目，只用 NumPy，不用任何深度学习框架。",
}


def common_sense_answer(query):
    """查询内置常识与项目介绍；返回 None 表示没有收录。"""
    key = "".join(ch for ch in (query or "").strip().lower()
                  if not ch.isspace() and ch not in "?？!！.。,，、~～'’´`")
    if key in _PROJECT_QUESTION_KEYS:
        return _PROJECT_INTRO
    if key in _ENGLISH_IDENTITY:
        return _ENGLISH_IDENTITY[key]
    # 去掉寒暄前缀（hi/hello/hey）再试，如 "hi, what's your name"
    for prefix in ("hi", "hello", "hey"):
        if key.startswith(prefix) and key[len(prefix):] in _ENGLISH_IDENTITY:
            return _ENGLISH_IDENTITY[key[len(prefix):]]
    return COMMON_SENSE.get(key)


def is_latin_heavy(text, min_letters=2, ratio=0.6):
    """输入是否以拉丁字母为主（且不含中文）。

    中文字符级模型对纯英文输入没有可靠的生成能力：英文字母虽然在小词表里，
    但模型只学过中文任务型对话，会拼出无意义的场所名。含中文的输入不拦，
    例如「Python 是什么」仍走正常的知识库/生成流程。
    """
    text = (text or "").strip()
    letters = [ch for ch in text if ch.isascii() and ch.isalpha()]
    has_cjk = any(CJK_RANGE[0] <= ch <= CJK_RANGE[1] for ch in text)
    return (len(letters) >= min_letters and not has_cjk
            and len(letters) / max(len(text), 1) >= ratio)
