"""对话入口：python chat.py train / talk / ask"""

import argparse
import sys

from sinai_nn.chat import (
    CharTokenizer, CharTransformer, KnowledgeRetriever, acceptable_generation,
    generate, load_chat_model, save_chat_model, train_chat_model,
)
from sinai_nn.chat.data import (
    CORPUS, common_sense_answer, greeting_reply, is_latin_heavy, retrieve_chat_reply,
)
from sinai_nn.backend import device_name, is_gpu_available, set_device
from sinai_nn.chat.config import get_preset, list_presets
from sinai_nn.chat.reasoning import (
    format_trace, is_reliable_hit, reason, try_calculate,
)
from sinai_nn.paths import project_path
from sinai_nn.utils import set_seed

DEFAULT_CHAT_MODEL = project_path("checkpoints", "chat.npz")


def model_from_args(args):
    return CharTransformer(
        vocab_size=CharTokenizer(CORPUS).vocab_size,
        dim=args.dim, n_heads=args.heads, n_layers=args.layers,
        ff_hidden=args.ff_hidden, max_seq=args.max_seq,
        dtype=getattr(args, "dtype", "float64"),
    )


def command_train(args):
    set_seed(args.seed)
    tokenizer = CharTokenizer(CORPUS)
    model = model_from_args(args)
    print(f"词表大小 {tokenizer.vocab_size}")
    print(model.describe())
    print(f"语料 {len(CORPUS)} 句，开始训练生成模型")
    patience = args.early_stop_patience
    print("训练结束后会自动恢复原始 loss 最低点的权重（不是最后一步的权重）")
    if patience > 0:
        print(f"早停已开启：原始 loss 连续 {patience} 步没有创新低就提前停止"
              f"（--early-stop-patience 0 可关闭）")
    print("随时按 Ctrl+C 可安全停止：自动存断点，下次加 --resume 接着跑\n")
    train_chat_model(model, tokenizer, steps=args.steps, batch_size=args.batch_size,
                     seq_len=args.seq_len, lr=args.lr, log_every=args.log_every,
                     seed=args.seed, lr_decay=not args.no_lr_decay,
                     resume_from=args.resume, save_every=args.save_every,
                     final_checkpoint=args.checkpoint_out,
                     early_stop_patience=patience)
    save_chat_model(model, tokenizer, args.output)
    print(f"\n模型已保存到 {args.output}")
    print("试一句：", generate(model, tokenizer, "你好", temperature=0.8, seed=args.seed))


def build_answer(query, model, tokenizer, retriever, temperature=0.8, seed=None,
                 max_new=30, instruction=None):
    """混合应答：算式直算 → 查知识库 → 生成模型接话。返回 [(来源, 内容), ...]。

    ``instruction`` 是 system/用户注入的提示词：实质背景作为知识命中，
    简洁/详细偏好调整生成长度。
    """
    from sinai_nn.chat.prompt import (
        adjust_max_new, has_substantive_query, injection_relevant, parse_instruction,
    )

    answer = []
    parsed = parse_instruction(instruction) if instruction else {}
    max_new = adjust_max_new(max_new, instruction) if instruction else max_new

    calc_answer, expression, calc_error = try_calculate(query)
    if expression:
        return [("计算", calc_error or f"{expression} = {calc_answer}")]

    # 内置常识/项目介绍优先于 bigram 检索：精确问法不该被长条目蹭掉
    common = common_sense_answer(query)
    if common:
        return [("知识库", common)]

    # 提示词注入：system 里的实质背景优先于 bigram 检索（用户明确提供，可信）。
    # 但问题本身要有可回答的实词；像「s」这种空问题不能把背景整段回显，
    # 否则用户一设提示词就会觉得「只会回答提示词」。
    if parsed.get("knowledge") and injection_relevant(query, parsed["knowledge"]):
        return [("注入", parsed["knowledge"])]

    hits = retriever.retrieve(query)
    if hits and is_reliable_hit(query, hits[0][0]):
        # 高相关度命中才直接采用；低分命中交给后面的生成/推理兜底
        return [("知识库", hits[0][2])]

    # 英文寒暄和纯英文输入属于中文字符级模型的分布外，直接走安全回复
    greeting = greeting_reply(query)
    if greeting:
        return [("语料", greeting)]
    if is_latin_heavy(query):
        return [("语料", "我主要用中文对话。试试「你好」，或者问我这个项目本身的问题。")]

    # 「s」「?」这类没有实词的输入交给生成模型只会拼出碎片或报错，
    # 直接给一句追问，别让它看起来像在复读 system 提示词。
    if not has_substantive_query(query):
        return [("语料", "你好像只发了个别字符，把想问的问题说完整一点我再回答。")]

    # 小模型容易吐 EOS 或拼出碎片，换几个种子和温度再试
    generated = ""
    for attempt in range(3):
        try_seed = None if seed is None else seed + attempt * 7
        try_temp = temperature + 0.15 * attempt
        candidate = generate(model, tokenizer, query, max_new=max_new,
                             temperature=try_temp, seed=try_seed).strip()
        if acceptable_generation(candidate, query=query):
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


def command_reason(args):
    """思维链推理：拆解问题 → 检索网页 → 综合作答。

    默认走 mini 推理引擎（思考预算/多假设/验证/回溯/自适应推导），
    ``--engine classic`` 可切回旧版线性链。
    """
    set_seed(args.seed)
    engine = getattr(args, "engine", "deep")
    if engine == "deep":
        from sinai_nn.chat.engine import ThinkBudget, render as render_thought, think
        budget = ThinkBudget(max_hypotheses=args.max_hypotheses,
                             max_backtracks=args.max_backtracks,
                             use_web=not args.no_web)
        answer, nodes = think(args.question, budget=budget, use_web=not args.no_web)
        trace = [(node.stage, node.detail) for node in nodes]
        if getattr(args, "monologue", False) or args.show_trace:
            print("思考过程：")
            print(render_thought(nodes, "monologue"))
            print()
            print(f"思考预算：假设 {args.max_hypotheses} 条 / 回溯 {args.max_backtracks} 次")
            print()
    else:
        answer, trace = reason(args.question, use_web=not args.no_web)
        if getattr(args, "monologue", False):
            # DS 式自言自语：把真实轨迹渲染成第一人称思考，借蒸馏样本做风格示范
            from sinai_nn.chat.cot import build_monologue
            print("思考过程：")
            print(build_monologue(args.question, trace))
            print()
        elif args.show_trace:
            print("推理轨迹：")
            print(format_trace(trace))
            print()
    print(f"问: {args.question}")
    print(f"答: {answer or '（没有找到可靠证据，试试换个问法）'}")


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

    def add_device_arg(p):
        p.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                       help="计算设备；gpu 需装 CuPy（默认 cpu）")

    def add_model_args(p):
        p.add_argument("--model", default=DEFAULT_CHAT_MODEL)
        p.add_argument("--temperature", type=float, default=0.8)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--max-new", type=int, default=30)
        add_device_arg(p)

    p_train = sub.add_parser("train", help="训练对话模型")
    p_train.add_argument("--steps", type=int, default=600)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--seq-len", type=int, default=48)
    p_train.add_argument("--lr", type=float, default=0.003)
    p_train.add_argument("--log-every", type=int, default=50)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--no-lr-decay", action="store_true", help="关闭余弦学习率衰减")
    p_train.add_argument("--preset", choices=["tiny", "small", "balanced", "medium", "big", "plus", "large", "70b", "72b"],
                         default=None, help="规模预设；指定后覆盖 dim/heads/layers 等默认值")
    p_train.add_argument("--dim", type=int, default=64)
    p_train.add_argument("--heads", type=int, default=4)
    p_train.add_argument("--layers", type=int, default=2)
    p_train.add_argument("--ff-hidden", type=int, default=128)
    p_train.add_argument("--max-seq", type=int, default=96)
    p_train.add_argument("--dtype", choices=["float32", "float64"], default=None,
                         help="参数精度；预设自带 dtype，手动指定可覆盖")
    p_train.add_argument("--resume", default=None, help="从断点 .npz 恢复训练")
    p_train.add_argument("--save-every", type=int, default=25,
                         help="每 N 步保存一次断点（0=不保存；默认 25）")
    p_train.add_argument("--checkpoint-out", default=None,
                         help="段末额外写一份完整断点到该路径（分段接力用）")
    p_train.add_argument("--early-stop-patience", type=int, default=0,
                         help="原始 loss 连续 N 步没创新低就早停（默认 0=关闭；无论是否早停都会恢复最低点权重）")
    p_train.add_argument("--output", default=DEFAULT_CHAT_MODEL)
    add_device_arg(p_train)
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
    p_window.add_argument("--context-turns", type=int, default=20)
    p_window.add_argument("--no-context", action="store_true")
    p_window.add_argument("--no-history", action="store_true",
                          help="不读写 data/chat_history.json")
    p_window.add_argument("--engine", choices=["classic", "deep"], default="deep",
                          help="推理引擎：deep 自适应慢思考（默认），classic 旧线性链（窗口内 /engine 可切）")
    p_window.add_argument("--max-hypotheses", type=int, default=3,
                          help="deep 引擎最多尝试几条假设（默认 3）")
    p_window.add_argument("--max-backtracks", type=int, default=2,
                          help="deep 引擎最多回溯几次（默认 2）")
    p_window.set_defaults(func=lambda a: _launch_window(a))

    p_reason = sub.add_parser("reason", help="思维链 + Web 检索推理")
    p_reason.add_argument("question", help="要推理的问题")
    p_reason.add_argument("--show-trace", action="store_true", help="显示推理轨迹")
    p_reason.add_argument("--monologue", action="store_true",
                          help="用中文自言自语式思考链展示（只含本次真实推理轨迹）")
    p_reason.add_argument("--no-web", action="store_true", help="只用离线知识库")
    p_reason.add_argument("--engine", choices=["classic", "deep"], default="deep",
                          help="推理引擎：deep 自适应慢思考（默认），classic 旧版线性链")
    p_reason.add_argument("--max-hypotheses", type=int, default=3,
                          help="deep 引擎最多尝试几条假设（默认 3）")
    p_reason.add_argument("--max-backtracks", type=int, default=2,
                          help="deep 引擎最多回溯几次（默认 2）")
    p_reason.add_argument("--seed", type=int, default=42)
    p_reason.set_defaults(func=command_reason)

    args = parser.parse_args()

    # 设备切换必须在构造模型之前：GPU 模式下参数初始化时直接落到显存。
    if getattr(args, "device", "cpu") == "gpu":
        try:
            set_device("gpu")
        except RuntimeError as exc:
            print(f"错误：{exc}")
            sys.exit(2)
    if args.command != "reason":
        print(f"计算设备：{device_name()}"
              + ("（本机未装 CuPy，gpu 会自动报错）"
                 if getattr(args, "device", "cpu") == "gpu" and not is_gpu_available() else ""))

    # 预设只覆盖命令行未显式指定的结构参数，允许 --preset balanced --layers 6 这种微调
    if getattr(args, "preset", None):
        config = get_preset(args.preset)
        explicit = set()
        for token in sys.argv[1:]:
            if token.startswith("--"):
                explicit.add(token[2:].replace("-", "_"))
        for field in ("dim", "heads", "layers", "ff_hidden", "max_seq", "dtype"):
            if field not in explicit:
                key = {"heads": "n_heads", "layers": "n_layers"}.get(field, field)
                setattr(args, field, getattr(config, key))
        print(f"使用预设 {args.preset}：{config.n_params:,} 参数，"
              f"dtype={config.dtype}，训练内存约 {config.memory_gb(True):.2f} GB\n")

    args.func(args)


def _launch_window(args):
    from chat_window import ChatWindow
    args.context = not args.no_context
    set_seed(args.seed)
    ChatWindow(args).run()


if __name__ == "__main__":
    main()
