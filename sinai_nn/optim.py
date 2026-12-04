"""手写优化器：带动量的 SGD 与 Adam。"""

import numpy as np

from .backend import xp


class Optimizer:
    def __init__(self, params):
        # params: [(name, parameter array, gradient array), ...]
        self.params = params

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """随机梯度下降，可选动量。"""

    def __init__(self, params, lr=0.01, momentum=0.9):
        super().__init__(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.velocity = [xp.zeros_like(p) for _, p, _ in params]

    def step(self):
        for i, (_, param, grad) in enumerate(self.params):
            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * grad
            param += self.velocity[i]


class Adam(Optimizer):
    """Adam：一阶矩 + 二阶矩 + 偏差修正。"""

    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(params)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = [xp.zeros_like(p) for _, p, _ in params]
        self.v = [xp.zeros_like(p) for _, p, _ in params]

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, (_, param, grad) in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad ** 2)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            param -= self.lr * m_hat / (xp.sqrt(v_hat) + self.eps)
