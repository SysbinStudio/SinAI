"""手写损失函数。forward 返回标量均值，backward 返回已除以样本数的梯度。"""

import numpy as np

from .backend import xp, asarray
from .core import sigmoid, softmax


class MSELoss:
    """均方误差，用于回归任务。"""

    def forward(self, pred, target):
        self._pred = asarray(pred, dtype=np.float64)
        self._target = asarray(target, dtype=np.float64)
        diff = self._pred - self._target
        return float(xp.mean(diff ** 2))

    def backward(self):
        return 2.0 * (self._pred - self._target) / self._pred.size


class BCEWithLogitsLoss:
    """直接吃 logits 的二分类交叉熵，数值上比 sigmoid + BCE 稳定。"""

    def forward(self, pred, target):
        z = asarray(pred, dtype=np.float64)
        y = asarray(target, dtype=np.float64).reshape(z.shape)
        self._z, self._y = z, y
        # log(sigmoid(z)) 的稳定形式：max(z, 0) - z*y + log(1 + exp(-|z|))
        term = xp.maximum(z, 0.0) - z * y + xp.log1p(xp.exp(-xp.abs(z)))
        return float(xp.mean(term))

    def backward(self):
        return (sigmoid(self._z) - self._y) / self._z.size


class CrossEntropyLoss:
    """多分类交叉熵，target 为类索引 (n,)。"""

    def forward(self, pred, target):
        z = asarray(pred, dtype=np.float64)
        y = asarray(target, dtype=np.int64).reshape(-1)
        self._y = y
        self._probs = softmax(z)
        n = z.shape[0]
        picked = xp.clip(self._probs[xp.arange(n), y], 1e-12, 1.0)
        return float(-xp.mean(xp.log(picked)))

    def backward(self):
        dout = self._probs.copy()
        dout[xp.arange(self._y.shape[0]), self._y] -= 1.0
        return dout / self._y.shape[0]
