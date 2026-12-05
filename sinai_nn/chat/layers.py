"""手写 Transformer 积木：Embedding / LayerNorm / 多头因果注意力 / FFN / Block。

全部基于 NumPy，前向与反向都自己算，不用 autograd。
"""

import numpy as np

from ..backend import xp, asarray
from ..core import Layer, Linear, Module, ReLU, Sequential


class Embedding(Layer):
    """把整数 id 映射成向量，反向时把梯度累加回对应行。"""

    def __init__(self, vocab_size, dim):
        super().__init__()
        self.params["E"] = asarray(np.random.randn(int(vocab_size), int(dim)) * 0.02)
        self.grads = {name: xp.zeros_like(value) for name, value in self.params.items()}

    def forward(self, ids):
        self._ids = asarray(ids, dtype=np.int64)
        return self.params["E"][self._ids]

    def backward(self, dout):
        rows = self._ids.ravel()
        xp.add.at(self.grads["E"], rows,
                  asarray(dout).reshape(-1, self.params["E"].shape[1]))
        return None  # 输入是 id，不需要往上传梯度


class LayerNorm(Layer):
    """层归一化，参数 gamma / beta。"""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = float(eps)
        self.params["gamma"] = asarray(np.ones(int(dim), dtype=np.float64))
        self.params["beta"] = asarray(np.zeros(int(dim), dtype=np.float64))
        self.grads = {name: xp.zeros_like(value) for name, value in self.params.items()}

    def forward(self, x):
        x = asarray(x, dtype=np.float64)
        self._mu = x.mean(axis=-1, keepdims=True)
        self._var = x.var(axis=-1, keepdims=True)
        self._inv = 1.0 / xp.sqrt(self._var + self.eps)
        self._xhat = (x - self._mu) * self._inv
        return self.params["gamma"] * self._xhat + self.params["beta"]

    def backward(self, dout):
        dout = asarray(dout, dtype=np.float64)
        axes = tuple(range(dout.ndim - 1))
        self.grads["beta"] += dout.sum(axis=axes)
        self.grads["gamma"] += (dout * self._xhat).sum(axis=axes)
        dxhat = dout * self.params["gamma"]
        dx = self._inv * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                          - self._xhat * (dxhat * self._xhat).mean(axis=-1, keepdims=True))
        return dx


def _softmax_last(x):
    shifted = x - xp.max(x, axis=-1, keepdims=True)
    exp = xp.exp(shifted)
    return exp / xp.sum(exp, axis=-1, keepdims=True)


class MultiHeadAttention(Layer):
    """因果多头自注意力：只看当前位置之前的 token。"""

    def __init__(self, dim, n_heads):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("dim 必须能被 n_heads 整除")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.d_head = self.dim // self.n_heads
        for name in ("Wq", "Wk", "Wv", "Wo"):
            self.params[name] = asarray(
                np.random.randn(self.dim, self.dim) * np.sqrt(2.0 / self.dim))
        self.grads = {name: xp.zeros_like(value) for name, value in self.params.items()}

    def _split(self, value):
        n, t, _ = value.shape
        return value.reshape(n, t, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

    def _merge(self, value):
        n, h, t, dh = value.shape
        return value.transpose(0, 2, 1, 3).reshape(n, t, self.dim)

    def forward(self, x, causal=True):
        x = asarray(x, dtype=np.float64)
        n, t, _ = x.shape
        self._x = x
        self._causal = causal
        q = self._split(x @ self.params["Wq"])
        k = self._split(x @ self.params["Wk"])
        v = self._split(x @ self.params["Wv"])
        self._q, self._k, self._v = q, k, v

        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(self.d_head)
        if causal:
            mask = xp.triu(xp.ones((t, t), dtype=bool), k=1)
            scores = xp.where(mask[None, None, :, :], -1e9, scores)
        self._probs = _softmax_last(scores)
        context = self._merge(self._probs @ v)
        self._context = context
        return context @ self.params["Wo"]

    def backward(self, dout):
        dout = asarray(dout, dtype=np.float64)
        n, t, _ = self._x.shape
        scale = np.sqrt(self.d_head)

        self.grads["Wo"] += self._context.reshape(-1, self.dim).T @ dout.reshape(-1, self.dim)
        dcontext = (dout @ self.params["Wo"].T).reshape(n, t, self.dim)
        dattn = self._split(dcontext)

        dv = self._probs.transpose(0, 1, 3, 2) @ dattn
        dprobs = dattn @ self._v.transpose(0, 1, 3, 2)
        dscores = self._probs * (dprobs - xp.sum(dprobs * self._probs, axis=-1, keepdims=True))

        dq = (dscores @ self._k) / scale
        dk = (dscores.transpose(0, 1, 3, 2) @ self._q) / scale

        x_flat = self._x.reshape(-1, self.dim)
        dq_flat = self._merge(dq).reshape(-1, self.dim)
        dk_flat = self._merge(dk).reshape(-1, self.dim)
        dv_flat = self._merge(dv).reshape(-1, self.dim)
        self.grads["Wq"] += x_flat.T @ dq_flat
        self.grads["Wk"] += x_flat.T @ dk_flat
        self.grads["Wv"] += x_flat.T @ dv_flat

        # 先合并多头回到 (n, t, dim)，再乘投影矩阵的转置
        dx = (self._merge(dq) @ self.params["Wq"].T
              + self._merge(dk) @ self.params["Wk"].T
              + self._merge(dv) @ self.params["Wv"].T)
        return dx


class TransformerBlock(Module):
    """Pre-LN 结构：LayerNorm -> 注意力 -> 残差 -> LayerNorm -> FFN -> 残差。"""

    def __init__(self, dim, n_heads, ff_hidden):
        super().__init__()
        self.ln1 = LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, n_heads)
        self.ln2 = LayerNorm(dim)
        self.ffn = Sequential(Linear(dim, ff_hidden), ReLU(), Linear(ff_hidden, dim))

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x

    def backward(self, dout):
        d_x1 = dout + self.ln2.backward(self.ffn.backward(dout))
        dx = d_x1 + self.ln1.backward(self.attn.backward(d_x1))
        return dx
