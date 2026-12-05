"""字符级 Transformer 语言模型：自回归地一个字一个字往外吐。"""

import numpy as np

from ..backend import xp, asarray
from ..core import Linear, Module
from .layers import Embedding, LayerNorm, TransformerBlock
from ..core import softmax


class CharTransformer(Module):
    def __init__(self, vocab_size, dim=64, n_heads=4, n_layers=2, ff_hidden=128,
                 max_seq=96, dtype="float64"):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ff_hidden = int(ff_hidden)
        self.max_seq = int(max_seq)

        self.token_embed = Embedding(self.vocab_size, self.dim)
        self.pos_embed = Embedding(self.max_seq, self.dim)
        self.blocks = [TransformerBlock(self.dim, self.n_heads, self.ff_hidden)
                       for _ in range(self.n_layers)]
        self.ln_final = LayerNorm(self.dim)
        self.head = Linear(self.dim, self.vocab_size)
        self.dtype = np.dtype(dtype)
        if self.dtype == np.float32:
            self.to_float32()

    def to_float32(self):
        """把所有参数和梯度转成 float32，内存减半。"""
        for module in self._all_param_modules():
            for key in list(module.params):
                module.params[key] = module.params[key].astype(np.float32)
                module.grads[key] = xp.zeros_like(module.params[key])
        self.dtype = np.dtype("float32")

    def _all_param_modules(self):
        modules = [self.token_embed, self.pos_embed, self.ln_final, self.head]
        for block in self.blocks:
            modules.extend([block.ln1, block.attn, block.ln2])
            modules.extend(block.ffn.layers)
        return modules

    def forward(self, ids):
        ids = asarray(ids, dtype=np.int64)
        t = ids.shape[1]
        if t > self.max_seq:
            raise ValueError(f"序列长度 {t} 超过 max_seq={self.max_seq}")
        positions = xp.broadcast_to(xp.arange(t)[None, :], ids.shape)
        x = self.token_embed.forward(ids) + self.pos_embed.forward(positions)
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_final.forward(x)
        return self.head.forward(x)

    def backward(self, dlogits):
        dout = self.ln_final.backward(self.head.backward(dlogits))
        for block in reversed(self.blocks):
            dout = block.backward(dout)
        self.token_embed.backward(dout)
        self.pos_embed.backward(dout)
        return dout

    def next_token_probs(self, ids, temperature=1.0):
        """给定上下文，返回下一个字符的概率分布。"""
        logits = self.forward(ids)[0, -1]
        logits = logits / max(float(temperature), 1e-6)
        logits -= xp.max(logits)
        exp = xp.exp(logits)
        return exp / xp.sum(exp)

    def describe(self):
        n_params = sum(param.size for _, param, _ in self.parameters())
        return (f"CharTransformer(vocab={self.vocab_size}, dim={self.dim}, "
                f"heads={self.n_heads}, layers={self.n_layers}, "
                f"max_seq={self.max_seq}, params={n_params})")
