"""通用工具：随机种子、模型保存与加载。"""

import os
import random

import numpy as np

from .paths import resolve_existing


def set_seed(seed=42):
    """固定随机性，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)


def _safe_key(name):
    return "".join(char if char.isalnum() else "_" for char in name)


def save_model(model, path):
    """把模型参数保存为 .npz，不依赖 pickle。"""
    params = {_safe_key(name): param for name, param, _ in model.parameters()}
    if len(params) != len(set(params)):
        raise ValueError("参数名转换后出现冲突，无法保存")
    config = np.array([model.n_features, *model.head_outputs,
                       model.hidden, model.head_hidden], dtype=np.int64)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    np.savez(path, config=config, **params)
    return path


def load_model(model, path):
    """从 .npz 恢复参数，要求模型结构与保存时一致。"""
    path = resolve_existing(path)
    expected = np.array([model.n_features, *model.head_outputs,
                         model.hidden, model.head_hidden], dtype=np.int64)
    with np.load(path) as data:
        if not np.array_equal(data["config"], expected):
            raise ValueError(f"模型结构不匹配：期望 {expected.tolist()}，"
                             f"文件里是 {data['config'].tolist()}")
        for name, param, _ in model.parameters():
            key = _safe_key(name)
            if key not in data:
                raise KeyError(f"权重文件中缺少参数 {name} (键 {key})")
            param[...] = data[key]
    model.zero_grad()
    return model
