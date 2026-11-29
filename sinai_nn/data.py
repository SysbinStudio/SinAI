"""合成三个任务的数据集，避免任何外部下载依赖。"""

import math

import numpy as np

TASK_NAMES = ("regression", "binary", "multiclass")


class DataLoader:
    """极简小批量迭代器。"""

    def __init__(self, x, y, batch_size=64, seed=0, shuffle=True):
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return math.ceil(len(self.x) / self.batch_size)

    def batches(self):
        index = np.arange(len(self.x))
        if self.shuffle:
            self.rng.shuffle(index)
        for start in range(0, len(index), self.batch_size):
            selected = index[start:start + self.batch_size]
            yield self.x[selected], self.y[selected]


def make_datasets(n_samples=1200, seed=42, test_ratio=0.2):
    """生成三个共享同一输入维度 (4) 的任务，返回 (训练集列表, 测试集列表)。

    任务 0 回归：y = sin(x0) + 0.5*cos(1.5*x1) + 0.1*x2 + 噪声
    任务 1 二分类：x0*x1 + 0.8*x2 - 0.3*x3 > 0
    任务 2 三分类：由 atan2(x1, x0) + 0.4*x2 的角度扇区决定
    """
    rng = np.random.default_rng(seed)
    n_samples = int(n_samples)
    n_test = int(n_samples * test_ratio)

    datasets = []

    # 任务 0：非线性回归
    x0 = rng.uniform(-2.0, 2.0, size=(n_samples, 4))
    y0 = (np.sin(x0[:, 0]) + 0.5 * np.cos(1.5 * x0[:, 1]) + 0.1 * x0[:, 2])
    y0 = y0[:, None] + rng.normal(0.0, 0.03, size=(n_samples, 1))
    datasets.append((x0, y0))

    # 任务 1：非线性二分类（带 2% 标签噪声）
    x1 = rng.normal(0.0, 1.0, size=(n_samples, 4))
    score = x1[:, 0] * x1[:, 1] + 0.8 * x1[:, 2] - 0.3 * x1[:, 3]
    y1 = (score > 0).astype(np.int64)
    flip = rng.random(n_samples) < 0.02
    y1[flip] = 1 - y1[flip]
    datasets.append((x1, y1))

    # 任务 2：角度三分类
    x2 = rng.normal(0.0, 1.0, size=(n_samples, 4))
    angle = np.arctan2(x2[:, 1], x2[:, 0]) + 0.4 * x2[:, 2]
    y2 = np.floor((angle + np.pi) / (2.0 * np.pi / 3.0)).astype(np.int64)
    datasets.append((x2, np.clip(y2, 0, 2)))

    train_sets, test_sets = [], []
    for x, y in datasets:
        order = rng.permutation(n_samples)
        test_idx, train_idx = order[:n_test], order[n_test:]
        test_sets.append((x[test_idx], y[test_idx]))
        train_sets.append((x[train_idx], y[train_idx]))
    return train_sets, test_sets
