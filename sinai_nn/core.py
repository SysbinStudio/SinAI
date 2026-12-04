"""最基础的神经网络积木：模块、层、激活函数、顺序容器。

全部用 NumPy 手写，不依赖任何深度学习框架。
"""

import numpy as np

from .backend import xp, asarray


def sigmoid(z):
    """数值稳定的 sigmoid。"""
    z = asarray(z, dtype=np.float64)
    out = xp.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + xp.exp(-z[pos]))
    exp_z = xp.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def softmax(z):
    """按行做数值稳定的 softmax。"""
    z = asarray(z, dtype=np.float64)
    shifted = z - xp.max(z, axis=1, keepdims=True)
    exp_z = xp.exp(shifted)
    return exp_z / xp.sum(exp_z, axis=1, keepdims=True)


class Module:
    """可训练模块的基类，提供参数收集与梯度清零。"""

    def parameters(self):
        """返回 [(参数名, 参数数组, 梯度数组), ...]。"""
        items = []
        for key, value in self.__dict__.items():
            if isinstance(value, Module):
                for name, param, grad in value.parameters():
                    items.append((f"{key}.{name}", param, grad))
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    if isinstance(item, Module):
                        for name, param, grad in item.parameters():
                            items.append((f"{key}[{index}].{name}", param, grad))
        return items

    def zero_grad(self):
        for _, _, grad in self.parameters():
            grad[...] = 0.0

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, *args, **kwargs):
        raise NotImplementedError


class Layer(Module):
    """带参数的层：参数名到数组的映射。"""

    def __init__(self):
        self.params = {}
        self.grads = {}

    def parameters(self):
        return [(name, self.params[name], self.grads[name]) for name in self.params]


class Linear(Layer):
    """全连接层 y = x @ W + b，使用 He 初始化。"""

    def __init__(self, in_features, out_features):
        super().__init__()
        scale = np.sqrt(2.0 / max(int(in_features), 1))
        # 参数在 CPU 初始化，再 by asarray 上传到当前设备（GPU 模式）；
        # 标量 sqrt 与随机源保留 numpy，保证跨设备初始化一致、可复现。
        self.params["W"] = asarray(np.random.randn(int(in_features), int(out_features)) * scale)
        self.params["b"] = asarray(np.zeros(int(out_features), dtype=np.float64))
        self.grads = {name: xp.zeros_like(value) for name, value in self.params.items()}
        self.in_features = int(in_features)
        self.out_features = int(out_features)

    def forward(self, x):
        self._x = asarray(x, dtype=np.float64)
        return self._x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        dout = asarray(dout, dtype=np.float64)
        # 兼容任意前导维度：(batch, in) 或 (batch, seq, in)
        x_flat = self._x.reshape(-1, self.in_features)
        dout_flat = dout.reshape(-1, self.out_features)
        self.grads["W"] += x_flat.T @ dout_flat
        self.grads["b"] += xp.sum(dout_flat, axis=0)
        return (dout_flat @ self.params["W"].T).reshape(
            *self._x.shape[:-1], self.in_features)


class ReLU(Layer):
    """修正线性单元 max(0, x)。"""

    def forward(self, x):
        x = asarray(x, dtype=np.float64)
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        return asarray(dout, dtype=np.float64) * self._mask


class Tanh(Layer):
    """双曲正切激活。"""

    def forward(self, x):
        self._y = xp.tanh(asarray(x, dtype=np.float64))
        return self._y

    def backward(self, dout):
        return asarray(dout, dtype=np.float64) * (1.0 - self._y ** 2)


class Sigmoid(Layer):
    """Sigmoid 激活（一般直接用 BCEWithLogitsLoss 更稳定）。"""

    def forward(self, x):
        self._y = sigmoid(asarray(x, dtype=np.float64))
        return self._y

    def backward(self, dout):
        return asarray(dout, dtype=np.float64) * self._y * (1.0 - self._y)


class Sequential(Module):
    """把若干层串起来，前向顺序执行、反向逆序执行。"""

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, index):
        return self.layers[index]
