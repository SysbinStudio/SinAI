"""字符级 Transformer 的训练、生成与权重持久化。

既可作为包内模块导入（``from sinai_nn.chat.train import ...``），
也可直接用 ``python sinai_nn/chat/train.py`` 跑一个默认训练。
"""

import json
import math
import os
import signal
import sys
import threading

import numpy as np

# 直接运行本文件时没有父包，相对导入会失败。把项目根加进 sys.path 后
# 改用绝对导入，import 方式与作为模块导入时保持一致。
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from sinai_nn.backend import asarray, to_numpy
    from sinai_nn.losses import CrossEntropyLoss
    from sinai_nn.optim import Adam
    from sinai_nn.paths import resolve_existing
    from sinai_nn.chat.data import BOS, EOS, CharTokenizer, CORPUS, build_corpus_ids
    from sinai_nn.chat.model import CharTransformer
else:
    from ..backend import asarray, to_numpy
    from ..losses import CrossEntropyLoss
    from ..optim import Adam
    from ..paths import resolve_existing
    from .data import BOS, EOS, CharTokenizer, CORPUS, build_corpus_ids
    from .model import CharTransformer


# 优雅停止：收到 Ctrl+C / SIGTERM 时置位，训练循环在下一步存盘后退出。
_STOP_EVENT = threading.Event()


def _install_stop_handler():
    """把 Ctrl+C 和 SIGTERM 转成停止请求，而不是直接杀进程。"""
    def _on_signal(signum, frame):
        _STOP_EVENT.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass  # 非主线程或平台不支持时忽略
    _STOP_EVENT.clear()


def sample_batch(ids, batch_size, seq_len, rng):
    max_start = max(len(ids) - seq_len - 1, 1)
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([ids[s:s + seq_len] for s in starts])
    y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    return x, y


def save_checkpoint(path, model, optimizer, step, rng, smooth, best_smooth, history,
                    best_params=None, best_raw=None, best_raw_step=None):
    """保存断点：模型参数 + Adam 状态 + 进度 + RNG，支持中途恢复。

    ``best_params`` 是原始 loss 最低点的权重快照，单独存成 ``bp{i}``。
    这样早停后从断点恢复时，仍能拿回真正的最低点权重，而不是最后一步的权重。
    """
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    payload = {"step": np.array(step), "rng_state": _rng_state(rng),
               "smooth": np.array(smooth if smooth is not None else 0.0),
               "best_smooth": np.array(best_smooth),
               "history": np.asarray(history, dtype=np.float64),
               "best_raw": np.array(best_raw if best_raw is not None else float("inf")),
               "best_raw_step": np.array(best_raw_step if best_raw_step is not None else 0)}
    for i, (_, param, _) in enumerate(model.parameters()):
        # GPU 参数必须先拿回 CPU 才能进 np.savez
        payload[f"p{i}"] = to_numpy(param)
        payload[f"m{i}"] = to_numpy(optimizer.m[i])
        payload[f"v{i}"] = to_numpy(optimizer.v[i])
        if best_params is not None:
            payload[f"bp{i}"] = to_numpy(best_params[i])
    np.savez(path, **payload)
    return path


def _rng_state(rng):
    """PCG64 state 含 128 位整数，用 JSON 字符串存进 npz。"""
    state = rng.bit_generator.state
    encoded = {
        "bit_generator": state["bit_generator"],
        "state": {k: f"int:{v}" for k, v in state["state"].items()},
        "has_uint32": state["has_uint32"],
        "uinteger": state["uinteger"],
    }
    return np.array(json.dumps(encoded), dtype=np.str_)


def _restore_rng(rng, raw):
    encoded = json.loads(str(raw))
    state = rng.bit_generator.state
    state["bit_generator"] = encoded["bit_generator"]
    state["state"] = {k: int(v[4:]) if v.startswith("int:") else v
                      for k, v in encoded["state"].items()}
    state["has_uint32"] = encoded["has_uint32"]
    state["uinteger"] = encoded["uinteger"]
    rng.bit_generator.state = state


def early_stop_state(loss, best, stale, patience):
    """按原始 loss 更新早停状态，返回 ``(best, stale, improved)``。

    只认严格低于历史最低（留 1e-12 容差）才算创新低，避免噪声把计数器反复清零。
    ``patience<=0`` 表示关闭早停，此时只记录最低值、不累计停滞步数。
    """
    loss = float(loss)
    improved = loss < best - 1e-12
    if improved:
        best, stale = loss, 0
    elif patience > 0:
        stale += 1
    return best, stale, improved


def train_chat_model(model, tokenizer, steps=400, batch_size=16, seq_len=48,
                     lr=0.003, log_every=50, seed=42, verbose=True,
                     lr_decay=True, restore_best=True,
                     resume_from=None, save_every=0, final_checkpoint=None,
                     early_stop_patience=0):
    """训练对话模型。

    ``resume_from`` 指向 ``save_checkpoint`` 写出的 .npz，恢复后接着上次步数训练。
    ``save_every>0`` 时每 N 步写一次断点（写到 ``resume_from`` 或 ``save_path``）。
    ``final_checkpoint`` 在最后一步额外写一份完整断点，供分段训练接力使用；
    它保存的是最后一步的参数与优化器状态（在恢复最优权重之前），保证两者一致。

    无论早停是否开启，训练结束都会把**原始 loss 最低点**的权重恢复到模型，
    并写进断点的 ``bp{i}`` 字段（旧断点没有该字段时退回 EMA 平滑口径）。
    ``early_stop_patience>0`` 才额外开启早停：原始 loss 连续 N 步没创新低就提前停止。
    默认关闭，因为单步 loss 噪声大，早停可能在真正的最低点出现前就误停。
    """
    _install_stop_handler()
    ids = build_corpus_ids(tokenizer)
    rng = np.random.default_rng(seed)
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = CrossEntropyLoss()
    history = []
    smooth = None
    best_smooth = float("inf")
    best_params = None
    best_raw = float("inf")
    best_raw_step = 0
    best_raw_params = None
    stale = 0
    patience = max(0, int(early_stop_patience))
    start_step = 1

    if resume_from and os.path.exists(resume_from):
        with np.load(resume_from, allow_pickle=False) as data:
            start_step = int(data["step"]) + 1
            _restore_rng(rng, data["rng_state"])
            smooth = float(data["smooth"]) or None
            best_smooth = float(data["best_smooth"])
            history = [float(x) for x in data["history"]]
            if "best_raw" in data.files:
                best_raw = float(data["best_raw"])
                best_raw_step = int(data["best_raw_step"])
            elif history:
                # 旧断点没有单独字段：从 history 反推最低点（但没有权重快照）
                best_raw = min(history)
                best_raw_step = int(np.argmin(history)) + 1
            if history:
                stale = max(0, len(history) - best_raw_step)
            params = list(model.parameters())
            has_best_snapshot = "bp0" in data.files
            if has_best_snapshot:
                best_raw_params = []
            for i, (_, param, _) in enumerate(params):
                # npz 里是 CPU 数组，恢复到当前设备（GPU 模式下需上传）
                param[...] = asarray(data[f"p{i}"])
                optimizer.m[i] = asarray(data[f"m{i}"])
                optimizer.v[i] = asarray(data[f"v{i}"])
                if has_best_snapshot:
                    best_raw_params.append(asarray(data[f"bp{i}"]))
            optimizer.t = start_step - 1
        if verbose:
            print(f"从断点恢复：已完成 {start_step - 1} 步，继续训练到 {steps} 步"
                  f"（原始 loss 最低 {best_raw:.4f} @ 第 {best_raw_step} 步，"
                  f"已停滞 {stale} 步）" if history else
                  f"从断点恢复：已完成 {start_step - 1} 步，继续训练到 {steps} 步")

    if start_step > steps:
        if verbose:
            print(f"断点已完成 {start_step - 1} 步，无需继续")
        return history

    early_stopped = False
    stopped_by_signal = False
    for step in range(start_step, int(steps) + 1):
        # 收到停止请求：把已完成的最新一步存成断点，然后干净退出。
        # 没有 --resume 时也要存盘：优先写段末断点，其次写默认路径，
        # 避免「Ctrl+C 看似存了、实际 resume_from=None 什么都没写」。
        if _STOP_EVENT.is_set():
            stopped_by_signal = True
            done = step - 1
            target = resume_from or final_checkpoint or "checkpoints/chat.resume.npz"
            if done >= start_step - 1:
                save_checkpoint(target, model, optimizer, done, rng,
                                smooth, best_smooth, history,
                                best_params=best_raw_params,
                                best_raw=best_raw, best_raw_step=best_raw_step)
            if verbose:
                print(f"\n收到停止请求，已在第 {done} 步存盘 → {target}")
            break

        # 余弦衰减：前期大步学，后期小步收敛，避免末段 loss 反弹
        if lr_decay:
            progress = (step - 1) / max(int(steps) - 1, 1)
            optimizer.lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))

        model.zero_grad()
        x, y = sample_batch(ids, batch_size, seq_len, rng)
        logits = model.forward(x)
        loss = loss_fn.forward(logits.reshape(-1, model.vocab_size), y.reshape(-1))
        dlogits = loss_fn.backward().reshape(logits.shape)
        model.backward(dlogits)
        optimizer.step()
        history.append(loss)

        smooth = float(loss) if smooth is None else 0.95 * smooth + 0.05 * float(loss)
        if restore_best and smooth < best_smooth:
            best_smooth = smooth
            # 权重快照拉回 CPU 保存：训练中仅用于结束时恢复/存断点，不参与计算。
            # 留在 GPU 会多占一份完整参数（大模型上直接导致 OOM）。
            best_params = [to_numpy(param) for _, param, _ in model.parameters()]

        # 原始 loss 口径的最低点：早停判据，与上面的 EMA 平滑口径独立
        best_raw, stale, improved = early_stop_state(loss, best_raw, stale, patience)
        if improved:
            best_raw_step = step
            best_raw_params = [to_numpy(param) for _, param, _ in model.parameters()]

        if verbose and (step == start_step or step % log_every == 0 or step == steps):
            extra = f"  raw_best={best_raw:.4f}@{best_raw_step}  stale={stale}" if patience else ""
            print(f"step {step:04d}/{steps}  loss={loss:.4f}  smooth={smooth:.4f}  "
                  f"lr={optimizer.lr:.5f}  ppl={min(np.exp(loss), 1e6):.1f}{extra}")

        if save_every and step % save_every == 0 and step < steps:
            target = resume_from or "checkpoints/chat.resume.npz"
            save_checkpoint(target, model, optimizer, step, rng, smooth, best_smooth, history,
                            best_params=best_raw_params,
                            best_raw=best_raw, best_raw_step=best_raw_step)
            if verbose:
                print(f"  断点已保存 → {target}")

        if patience and stale >= patience:
            early_stopped = True
            if verbose:
                print(f"\n早停：原始 loss 连续 {stale} 步没有创新低"
                      f"（最低 {best_raw:.4f} @ 第 {best_raw_step} 步，当前第 {step} 步）")
            if best_raw_params is not None:
                for (_, param, _), snapshot in zip(model.parameters(), best_raw_params):
                    # 快照存在 CPU，先上传回当前设备再赋值（CuPy 不接受 CPU 数组直接 [...] 赋值）
                    param[...] = asarray(snapshot)
                if verbose:
                    print(f"已恢复原始 loss 最低点的权重：第 {best_raw_step} 步")
            elif verbose:
                print("注意：旧断点没有最低点权重快照，只能沿用当前权重；新断点会保存 bp{i} 字段")
            # 清零动量，让断点里的参数与优化器状态处于同一起点
            optimizer.m = [np.zeros_like(m) for m in optimizer.m]
            optimizer.v = [np.zeros_like(v) for v in optimizer.v]
            optimizer.t = step
            target = resume_from or "checkpoints/chat.resume.npz"
            save_checkpoint(target, model, optimizer, step, rng, smooth, best_smooth, history,
                            best_params=best_raw_params,
                            best_raw=best_raw, best_raw_step=best_raw_step)
            if verbose:
                print(f"早停断点已保存 → {target}")
            break

    # 分段接力用：最后一步的完整状态（优化器/RNG 与参数一致），在恢复最优权重前保存。
    # 被 Ctrl+C 中断时绝不能走这里：否则会写一份「step=1000」的假完成断点，
    # 下次 --resume 会误判为已跑完而直接退出。中断的断点已由上面的 SIGINT 分支写好。
    if final_checkpoint and not early_stopped and not stopped_by_signal and start_step <= int(steps):
        save_checkpoint(final_checkpoint, model, optimizer, int(steps), rng,
                        smooth, best_smooth, history,
                        best_params=best_raw_params,
                        best_raw=best_raw, best_raw_step=best_raw_step)
        if verbose:
            print(f"段末断点已保存 → {final_checkpoint}")

    if not early_stopped:
        # 默认行为：跑满设定步数，但交出去的是原始 loss 最低点的权重
        if best_raw_params is not None:
            for (_, param, _), snapshot in zip(model.parameters(), best_raw_params):
                param[...] = asarray(snapshot)
            if verbose:
                print(f"恢复原始 loss 最低的权重：loss={best_raw:.4f} @ 第 {best_raw_step} 步")
        elif best_params is not None:
            # 兼容旧断点：没有 bp{i} 快照时退回 EMA 平滑口径
            for (_, param, _), snapshot in zip(model.parameters(), best_params):
                param[...] = asarray(snapshot)
            if verbose:
                print(f"恢复平滑 loss 最低的权重：smooth={best_smooth:.4f}")
    return history


def generate(model, tokenizer, prompt, max_new=40, temperature=0.8, seed=None):
    """自回归生成：从左到右一个字一个字采样，遇到 EOS 停止。"""
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt, add_bos=True)
    initial_len = len(ids)
    for _ in range(int(max_new)):
        context = np.array([ids[-model.max_seq:]], dtype=np.int64)
        probs = model.next_token_probs(context, temperature=temperature)
        # numpy 的 Generator.choice 不接受 GPU 数组做概率，拿回 CPU
        probs_cpu = to_numpy(probs)
        next_id = int(rng.choice(probs_cpu.shape[0], p=probs_cpu))
        if next_id == EOS:
            break
        ids.append(next_id)
    return tokenizer.decode(ids[initial_len:])


# 小模型偶尔会拼出没交流价值的碎片。用这组规则挡掉明显失败的生成，
# 交给检索兜底；CrossWOZ 里的正常对话常带逗号，所以标点不在这里过滤。
BAD_GENERATION_MARKERS = (
    "选项", "候选", "段落", "阅读", "文章", "摘要", "成语", "下划线",
    "填入", "问题：", "问：", "根据", "下列", "或也许", "或未知",
    "是真的吗", "正确", "错误", "答案",
)


# 生成结果里常见的场所名模板碎片：CrossWOZ 是订酒店/找餐厅的任务型对话，
# 分布外输入经常把这些片段拼出来，和当前问题毫无关系。
LOCATION_TEMPLATE_MARKERS = (
    "店)", "店、", "店，", "门店", "分店", "(店", "周边", "号院", "号楼", "地址是",
)
LOCATION_QUERY_HINTS = (
    "吃", "饭", "餐", "酒店", "住", "附近", "地址", "推荐", "哪", "店", "馆",
    "去", "订", "找",
)

# 生成结果里冒出的任务型问句碎片：用户在陈述/提问，模型却抛出
# 「xx的价格多少？」「评分是几分？」这类 CrossWOZ 模板，明显答非所问。
TASK_QUESTION_MARKERS = (
    "价格多少", "多少钱", "几分", "评分是", "几点开门", "营业时间",
    "有几个", "有什么菜", "怎么走", "离这里多远", "住几天",
)


def acceptable_generation(text, max_chars=60, query=None):
    """生成结果是否值得展示：干净、有开头、不循环重复、与输入相关。"""
    text = (text or "").strip()
    core = text.strip(" ，。、？！:;；\n\t")
    if not 2 <= len(core) <= max_chars:
        return False
    if text[0] in " ，。、？！:;；\n\t":
        return False
    # 「的。那没有啊？」「吧，想找一个……」这类从句子中间截出来的片段
    if core[0] in "的地得了吧啊呢吗哦嗯嘛呀":
        return False
    if any(marker in text for marker in BAD_GENERATION_MARKERS):
        return False
    # 输入没问地址/餐厅却吐出「xx(xx店)、xx周边」，直接挡掉
    if (query and any(marker in text for marker in LOCATION_TEMPLATE_MARKERS)
            and not any(hint in query for hint in LOCATION_QUERY_HINTS)):
        return False
    # 生成的是任务型问句碎片（「花椒风从鲜饭的价格多少？」）且输入并未问这些，挡掉
    if (query and text.rstrip().endswith(("？", "?"))
            and any(marker in text for marker in TASK_QUESTION_MARKERS)
            and not any(hint in query for hint in LOCATION_QUERY_HINTS + ("价格", "多少钱", "评分"))):
        return False
    # 小模型容易把同一个词反复拼，比如「评分，评分，评分是4.5分」
    grams = [core[i:i + 2] for i in range(len(core) - 1)]
    return not any(grams.count(gram) >= 3 for gram in set(grams))


def save_chat_model(model, tokenizer, path):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    config = np.array([model.vocab_size, model.dim, model.n_heads,
                       model.n_layers, model.ff_hidden, model.max_seq], dtype=np.int64)
    chars = np.array(tokenizer.id2char[3:], dtype=np.str_)
    arrays = {f"p{i}": to_numpy(param) for i, (_, param, _) in enumerate(model.parameters())}
    np.savez(path, config=config, chars=chars, **arrays)
    return path


def load_chat_model(path):
    path = resolve_existing(path)
    with np.load(path, allow_pickle=False) as data:
        vocab_size, dim, n_heads, n_layers, ff_hidden, max_seq = data["config"].tolist()
        tokenizer = CharTokenizer([])
        # 用保存时的字符表重建 tokenizer，保证 id 对齐
        tokenizer.id2char = ["<pad>", "<bos>", "<eos>"] + list(data["chars"])
        tokenizer.char2id = {char: i for i, char in enumerate(tokenizer.id2char)}
        model = CharTransformer(vocab_size, dim=dim, n_heads=n_heads,
                                n_layers=n_layers, ff_hidden=ff_hidden, max_seq=max_seq)
        for i, (_, param, _) in enumerate(model.parameters()):
            param[...] = asarray(data[f"p{i}"])
    model.zero_grad()
    return model, tokenizer


def _main():
    """直接运行本文件时的轻量入口；完整功能请用 ``python chat.py train``。"""
    import argparse

    parser = argparse.ArgumentParser(description="直接训练字符级对话模型")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--ff-hidden", type=int, default=128)
    parser.add_argument("--output", default="checkpoints/chat.npz")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-out", default=None)
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="原始 loss 连续 N 步没创新低就早停（默认 0=关闭；无论是否早停都会恢复最低点权重）")
    args = parser.parse_args()

    tokenizer = CharTokenizer(CORPUS)
    model = CharTransformer(tokenizer.vocab_size, dim=args.dim, n_heads=args.heads,
                            n_layers=args.layers, ff_hidden=args.ff_hidden)
    print(f"词表 {tokenizer.vocab_size}，语料 {len(CORPUS)} 句，开始训练")
    print("按 Ctrl+C 可安全停止并存断点\n")
    train_chat_model(model, tokenizer, steps=args.steps, batch_size=args.batch_size,
                     seq_len=args.seq_len, log_every=args.log_every,
                     resume_from=args.resume, save_every=args.save_every,
                     final_checkpoint=args.checkpoint_out,
                     early_stop_patience=args.early_stop_patience)
    save_chat_model(model, tokenizer, args.output)
    print(f"\n模型已保存到 {args.output}")
    print("试一句：", generate(model, tokenizer, "你好", temperature=0.8))


if __name__ == "__main__":
    _main()
