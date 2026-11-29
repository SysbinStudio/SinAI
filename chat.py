"""对话入口：python chat.py train / talk / ask"""

import argparse

from sinai_nn.chat import (
    CharTokenizer, CharTransformer, KnowledgeRetriever, acceptable_generation,
    generate, load_chat_model, save_chat_model, train_chat_model,
)
from sinai_nn.chat.data import CORPUS, retrieve_chat_reply
from sinai_nn.utils import set_seed

DEFAULT_CHAT_MODEL = "checkpoints/chat.npz"


def model_from_args(args):
    return CharTransformer(
        vocab_size=CharTokenizer(CORPUS).vocab_size,
        dim=args.dim, n_heads=args.heads, n_layers=args.layers,
        ff_hidden=args.ff_hidden, max_seq=args.max_seq,
    )


def command_train(args):
    set_seed(args.seed)
    tokenizer = CharTokenizer(CORPUS)
    model = model_from_args(args)
    print(f"词表大小 {tokenizer.vocab_size}")
    print(model.describe())
    print(f"语料 {len(CORPUS)} 句，开始训练生成模型\n")
    train_chat_model(model, tokenizer, steps=args.steps, batch_size=args.batch_size,
                     seq_len=args.seq_len, lr=args.lr, log_every=args.log_every,
                     seed=args.seed, lr_decay=not args.no_lr_decay)
    save_chat_model(model, tokenizer, args.output)
    print(f"\n模型已保存到 {args.output}")
    print("试一句：", generate(model, tokenizer, "你好", temperature=0.8, seed=args.seed))


def build_answer(query, model, tokenizer, retriever, temperature=0.8, seed=None, max_new=30):
    """混合应答：先查知识库，再用生成模型接话。返回 [(来源, 内容), ...]。"""
    answer = []
    hits = retriever.retrieve(query)
    if hits:
        # 有据可查时直接给知识库答案，不再叠加小模型的拼贴生成
        return [("知识库", hits[0][2])]

    # 小模型容易吐 EOS 或拼出碎片，换几个种子和温度再试
    generated = ""
    for attempt in range(3):
        try_seed = None if seed is None else seed + attempt * 7
        try_temp = temperature + 0.15 * attempt
        candidate = generate(model, tokenizer, query, max_new=max_new,
                             temperature=try_temp, seed=try_seed).strip()
        if acceptable_generation(candidate):
            generated = candidate
            break

    if generated:
        answer.append(("生成", generated))
    else:
        # 生成不合格时退回语料检索，并如实标注来源
        fallback = retrieve_chat_reply(query)
        if fallback:
            answer.append(("语料", fallback))
    return answer


def print_answer(query, parts):
    print(f"\n你: {query}")
    if not parts:
        print("小AI: （没想好怎么接，换个说法试试）")
        return
    for source, text in parts:
        label = source
        print(f"小AI[{label}]: {text}")


def load_for_chat(args):
    model, tokenizer = load_chat_model(args.model)
    retriever = KnowledgeRetriever()
    return model, tokenizer, retriever


def command_talk(args):
    model, tokenizer, retriever = load_for_chat(args)
    print(f"已加载 {args.model}，进入对话。输入 quit / exit 退出。\n")
    turn = 0
    while True:
        try:
            query = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit", "退出"):
            print("再见")
            break
        turn += 1
        parts = build_answer(query, model, tokenizer, retriever,
                             temperature=args.temperature, seed=args.seed + turn,
                             max_new=args.max_new)
        if not parts:
            print("小AI: （没想好怎么接，换个说法试试）")
            continue
        for source, text in parts:
            label = source
            print(f"小AI[{label}]: {text}")
        print()


def command_ask(args):
    model, tokenizer, retriever = load_for_chat(args)
    parts = build_answer(args.question, model, tokenizer, retriever,
                         temperature=args.temperature, seed=args.seed,
                         max_new=args.max_new)
    print_answer(args.question, parts)


def main():
    parser = argparse.ArgumentParser(description="纯 NumPy 手写字符级对话模型")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_model_args(p):
        p.add_argument("--model", default=DEFAULT_CHAT_MODEL)
        p.add_argument("--temperature", type=float, default=0.8)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--max-new", type=int, default=30)

    p_train = sub.add_parser("train", help="训练对话模型")
    p_train.add_argument("--steps", type=int, default=600)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--seq-len", type=int, default=48)
    p_train.add_argument("--lr", type=float, default=0.003)
    p_train.add_argument("--log-every", type=int, default=50)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--no-lr-decay", action="store_true", help="关闭余弦学习率衰减")
    p_train.add_argument("--dim", type=int, default=64)
    p_train.add_argument("--heads", type=int, default=4)
    p_train.add_argument("--layers", type=int, default=2)
    p_train.add_argument("--ff-hidden", type=int, default=128)
    p_train.add_argument("--max-seq", type=int, default=96)
    p_train.add_argument("--output", default=DEFAULT_CHAT_MODEL)
    p_train.set_defaults(func=command_train)

    p_talk = sub.add_parser("talk", help="进入交互对话")
    add_model_args(p_talk)
    p_talk.set_defaults(func=command_talk)

    p_ask = sub.add_parser("ask", help="问一句就走")
    add_model_args(p_ask)
    p_ask.add_argument("question")
    p_ask.set_defaults(func=command_ask)

    p_window = sub.add_parser("window", help="打开带多轮上下文的命令行对话窗口")
    add_model_args(p_window)
    p_window.add_argument("--context-turns", type=int, default=8)
    p_window.add_argument("--no-context", action="store_true")
    p_window.set_defaults(func=lambda a: _launch_window(a))

    args = parser.parse_args()
    args.func(args)


def _launch_window(args):
    from chat_window import ChatWindow
    args.context = not args.no_context
    set_seed(args.seed)
    ChatWindow(args).run()


if __name__ == "__main__":
    main()
