"""字符级 Transformer 的训练、生成与权重持久化。"""

import math
import os

import numpy as np

from ..losses import CrossEntropyLoss
from ..optim import Adam
from .data import BOS, EOS, CharTokenizer, CORPUS, build_corpus_ids
from .model import CharTransformer


def sample_batch(ids, batch_size, seq_len, rng):
    max_start = max(len(ids) - seq_len - 1, 1)
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([ids[s:s + seq_len] for s in starts])
    y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    return x, y


def train_chat_model(model, tokenizer, steps=400, batch_size=16, seq_len=48,
                     lr=0.003, log_every=50, seed=42, verbose=True,
                     lr_decay=True, restore_best=True):
    ids = build_corpus_ids(tokenizer)
    rng = np.random.default_rng(seed)
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = CrossEntropyLoss()
    history = []
    smooth = None
    best_smooth = float("inf")
    best_params = None

    for step in range(1, int(steps) + 1):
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
            best_params = [param.copy() for _, param, _ in model.parameters()]

        if verbose and (step == 1 or step % log_every == 0 or step == steps):
            print(f"step {step:04d}/{steps}  loss={loss:.4f}  smooth={smooth:.4f}  "
                  f"lr={optimizer.lr:.5f}  ppl={min(np.exp(loss), 1e6):.1f}")

    if best_params is not None:
        for (_, param, _), snapshot in zip(model.parameters(), best_params):
            param[...] = snapshot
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
        next_id = int(rng.choice(len(probs), p=probs))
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


def acceptable_generation(text, max_chars=60):
    """生成结果是否值得展示：干净、有开头、不循环重复。"""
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
    # 小模型容易把同一个词反复拼，比如「评分，评分，评分是4.5分」
    grams = [core[i:i + 2] for i in range(len(core) - 1)]
    return not any(grams.count(gram) >= 3 for gram in set(grams))


def save_chat_model(model, tokenizer, path):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    config = np.array([model.vocab_size, model.dim, model.n_heads,
                       model.n_layers, model.ff_hidden, model.max_seq], dtype=np.int64)
    chars = np.array(tokenizer.id2char[3:], dtype=np.str_)
    arrays = {f"p{i}": param for i, (_, param, _) in enumerate(model.parameters())}
    np.savez(path, config=config, chars=chars, **arrays)
    return path


def load_chat_model(path):
    with np.load(path, allow_pickle=False) as data:
        vocab_size, dim, n_heads, n_layers, ff_hidden, max_seq = data["config"].tolist()
        tokenizer = CharTokenizer([])
        # 用保存时的字符表重建 tokenizer，保证 id 对齐
        tokenizer.id2char = ["<pad>", "<bos>", "<eos>"] + list(data["chars"])
        tokenizer.char2id = {char: i for i, char in enumerate(tokenizer.id2char)}
        model = CharTransformer(vocab_size, dim=dim, n_heads=n_heads,
                                n_layers=n_layers, ff_hidden=ff_hidden, max_seq=max_seq)
        for i, (_, param, _) in enumerate(model.parameters()):
            param[...] = data[f"p{i}"]
    model.zero_grad()
    return model, tokenizer
