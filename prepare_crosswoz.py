"""把 CrossWOZ 原始对话转换成 SinAI 可用的语料与知识库。

数据来源：https://github.com/thu-coai/CrossWOZ
下载：data/crosswoz/train.json.zip（官方仓库，13.6 MB）。

CrossWOZ 是中文跨域任务型对话数据集（酒店/餐厅/景点/地铁/出租车）。
这里把每段对话里相邻的「用户一句话 → 系统一句话」抽成一条问答对，
语料按「问句 / 答句」交替写入，供字符级 Transformer 训练；
较短且有实质内容的问答另存为检索知识库。

输出：
    data/crosswoz_corpus.txt      逐行语料
    data/crosswoz_knowledge.json  检索问答对
"""

import argparse
import json
import os
import re
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data", "crosswoz")
SOURCE = os.path.join(DATA_DIR, "train.json.zip")
CORPUS_OUT = os.path.join(DATA_DIR, "crosswoz_corpus.txt")
KNOWLEDGE_OUT = os.path.join(DATA_DIR, "crosswoz_knowledge.json")

MAX_USER_CHARS = 120
MAX_SYS_CHARS = 160


def clean(text, max_chars=10 ** 9):
    if not isinstance(text, str):
        return ""
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def load_pairs(path=SOURCE):
    """从 zip 里直接读取，返回 [(用户话, 系统话), ...]。"""
    with zipfile.ZipFile(path) as archive:
        dialogues = json.load(archive.open("train.json"))
    pairs = []
    for dialogue in dialogues.values():
        messages = dialogue.get("messages", [])
        for current, following in zip(messages, messages[1:]):
            if current.get("role") != "usr" or following.get("role") != "sys":
                continue
            user = clean(current.get("content", ""), MAX_USER_CHARS)
            system = clean(following.get("content", ""), MAX_SYS_CHARS)
            if user and system:
                pairs.append((user, system))
    return pairs


def prepare(path=SOURCE, max_pairs=None):
    pairs = load_pairs(path)
    seen = set()
    unique = []
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        unique.append(pair)
    if max_pairs is not None:
        unique = unique[:int(max_pairs)]

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CORPUS_OUT, "w", encoding="utf-8") as handle:
        for user, system in unique:
            handle.write(user + "\n" + system + "\n")

    # 检索库只要短问题 + 有内容的回答；「好的」「是的」这类没信息量的丢掉
    knowledge = [[user, system] for user, system in unique
                 if len(user) <= 80 and len(system) >= 6]
    with open(KNOWLEDGE_OUT, "w", encoding="utf-8") as handle:
        json.dump(knowledge, handle, ensure_ascii=False, indent=1)

    chars = set("".join(u + s for u, s in unique))
    return {
        "pairs": len(unique),
        "knowledge": len(knowledge),
        "chars": len(chars),
        "corpus_lines": len(unique) * 2,
    }


def main():
    parser = argparse.ArgumentParser(description="预处理 CrossWOZ 原始对话")
    parser.add_argument("--max-pairs", type=int, default=None)
    args = parser.parse_args()
    if not os.path.exists(SOURCE):
        raise SystemExit(f"找不到 {SOURCE}，请先下载官方 train.json.zip")
    stats = prepare(max_pairs=args.max_pairs)
    print(f"问答对: {stats['pairs']:,}  语料行: {stats['corpus_lines']:,}")
    print(f"知识库: {stats['knowledge']:,}  字符表: {stats['chars']:,}")
    print(f"已写入 {CORPUS_OUT} 和 {KNOWLEDGE_OUT}")


if __name__ == "__main__":
    main()
