"""共享主干 + 任务头的单网络多任务模型。"""

import numpy as np

from .core import Linear, Module, ReLU, Sequential


class MultiTaskNet(Module):
    """一个网络同时服务多个任务。

    共享主干学习通用特征，每个任务拥有独立的输出头。
    任务编号以 one-hot 形式拼接到输入中，让主干知道当前在服务哪个任务。
    """

    def __init__(self, n_features=4, head_outputs=(1, 1, 3), hidden=64, head_hidden=32):
        super().__init__()
        self.n_features = int(n_features)
        self.head_outputs = tuple(int(x) for x in head_outputs)
        self.n_tasks = len(self.head_outputs)
        self.hidden = int(hidden)
        self.head_hidden = int(head_hidden)

        self.trunk = Sequential(
            Linear(self.n_features + self.n_tasks, self.hidden), ReLU(),
            Linear(self.hidden, self.hidden), ReLU(),
        )
        self.heads = [
            Sequential(
                Linear(self.hidden, self.head_hidden), ReLU(),
                Linear(self.head_hidden, out_dim),
            )
            for out_dim in self.head_outputs
        ]

    def _encode(self, x, task_id):
        x = np.asarray(x, dtype=np.float64)
        task_id = int(task_id)
        onehot = np.zeros((x.shape[0], self.n_tasks), dtype=np.float64)
        onehot[np.arange(x.shape[0]), task_id] = 1.0
        return np.concatenate([x, onehot], axis=1)

    def forward(self, x, task_id):
        """只跑指定任务的头，返回该任务的原始输出（logits 或回归值）。"""
        h = self.trunk.forward(self._encode(x, task_id))
        return self.heads[int(task_id)].forward(h)

    def forward_all(self, x):
        """返回所有任务头对同一批输入的输出，便于观察共享特征。"""
        h = self.trunk.forward(self._encode(x, 0))
        return [head.forward(h) for head in self.heads]

    def backward(self, dout, task_id):
        """梯度从任务头回传到共享主干（在同一个模型上累加）。"""
        grad = self.heads[int(task_id)].backward(dout)
        return self.trunk.backward(grad)

    def describe(self):
        n_params = sum(p.size for _, p, _ in self.parameters())
        return (
            f"MultiTaskNet(input={self.n_features}+{self.n_tasks}(task), "
            f"trunk={self.n_features + self.n_tasks}->{self.hidden}->{self.hidden}, "
            f"heads={self.head_outputs}, params={n_params})"
        )
