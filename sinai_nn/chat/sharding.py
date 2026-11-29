"""磁盘分片存储：把大模型权重摊到多个 .npy 文件，按需 mmap 载入。

小模型不需要这个；72B 这类配置用它把参数放到磁盘上而不是一次性塞进内存。
注意：能分片加载 ≠ 能在本机训练。训练仍需足够内存。
"""

import json
import os

import numpy as np


def shard_dir(path):
    """权重文件 checkpoints/chat.npz -> 分片目录 checkpoints/chat.shards/"""
    base = os.path.splitext(path)[0]
    return base + ".shards"


def shard_params(params, directory, shard_mb=256, dtype=None):
    """把参数数组顺序写入分片文件，返回 manifest。

    params: [(name, array), ...]
    """
    os.makedirs(directory, exist_ok=True)
    target = int(shard_mb * 1024 * 1024)
    manifest = {"shards": [], "params": [], "total_bytes": 0}
    current = []
    current_bytes = 0
    shard_index = 0

    def flush():
        nonlocal current, current_bytes, shard_index
        if not current:
            return
        filename = f"shard_{shard_index:04d}.npz"
        arrays = {f"a{i}": value for i, (_, value) in enumerate(current)}
        np.savez(os.path.join(directory, filename), **arrays)
        manifest["shards"].append({
            "file": filename,
            "params": [name for name, _ in current],
            "bytes": current_bytes,
        })
        current, current_bytes = [], 0
        shard_index += 1

    for name, value in params:
        value = np.asarray(value, dtype=dtype) if dtype else np.asarray(value)
        size = value.nbytes
        if current and current_bytes + size > target:
            flush()
        current.append((name, value))
        current_bytes += size
        manifest["params"].append({
            "name": name,
            "shard": shard_index,
            "key": f"a{len(current) - 1}",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        })
        manifest["total_bytes"] += size
    flush()

    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def open_shards(directory):
    """打开分片为 mmap 数组，返回 {name: np.memmap-backed ndarray}。"""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"分片目录不存在: {directory}")
    result = {}
    for filename in sorted(os.listdir(directory)):
        if not filename.startswith("shard_") or not filename.endswith(".npz"):
            continue
        with np.load(os.path.join(directory, filename), mmap_mode="r", allow_pickle=False) as data:
            for key in data.files:
                result[key] = data[key]
    return result


def shard_info(directory):
    """查看分片占用，不加载权重。"""
    if not os.path.isdir(directory):
        return None
    files = [f for f in os.listdir(directory) if f.startswith("shard_")]
    total = sum(os.path.getsize(os.path.join(directory, f)) for f in files)
    return {"shards": len(files), "bytes": total, "gb": total / (1024 ** 3)}
