"""模型规模配置：从 10 万参数一路到 72B，带精确参数量计算和内存预检。"""

import os
from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class ChatConfig:
    vocab_size: int = 235
    dim: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ff_hidden: int = 128
    max_seq: int = 96
    dtype: str = "float64"

    def __post_init__(self):
        if self.dim % self.n_heads != 0:
            raise ValueError("dim 必须能被 n_heads 整除")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype 只能是 float32 或 float64")

    @property
    def bytes_per_param(self):
        return 4 if self.dtype == "float32" else 8

    def param_breakdown(self):
        """逐组件列出参数量，和 CharTransformer 的实际参数严格对齐。"""
        d, h, v, n = self.dim, self.ff_hidden, self.vocab_size, self.n_layers
        # Embedding: token + position
        token_embed = v * d
        pos_embed = self.max_seq * d
        # 每个 block: ln1(2d) + attn(4d²) + ln2(2d) + ffn((d*h+h)+(h*d+d))
        per_block = 2 * d + 4 * d * d + 2 * d + (d * h + h) + (h * d + d)
        blocks = per_block * n
        # 最终 LayerNorm + 输出头（Linear 含偏置）
        ln_final = 2 * d
        head = d * v + v
        return {
            "token_embedding": token_embed,
            "position_embedding": pos_embed,
            "transformer_blocks": blocks,
            "final_layernorm": ln_final,
            "output_head": head,
            "total": token_embed + pos_embed + blocks + ln_final + head,
        }

    @property
    def n_params(self):
        return self.param_breakdown()["total"]

    def memory_gb(self, include_training=True):
        """估算内存：推理只算权重；训练含梯度 + Adam 两阶矩 = 4 倍权重。"""
        factor = 4 if include_training else 1
        return self.n_params * self.bytes_per_param * factor / (1024 ** 3)

    def fits_in_memory(self, include_training=True, safety=0.7):
        """用物理内存的 safety 比例做保守估计。"""
        available = self.available_memory_gb()
        if available is None:
            return None
        return self.memory_gb(include_training) <= available * safety

    @staticmethod
    def available_memory_gb():
        try:
            import psutil
            return psutil.virtual_memory().available / (1024 ** 3)
        except ImportError:
            pass
        # Windows  fallback: 用 PowerShell 查可用物理内存
        try:
            import subprocess
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0:
                return float(out.stdout.strip())
        except Exception:
            pass
        return None

    def summary(self):
        b = self.param_breakdown()
        lines = [
            f"配置: dim={self.dim} heads={self.n_heads} layers={self.n_layers} "
            f"ff={self.ff_hidden} vocab={self.vocab_size} dtype={self.dtype}",
            f"参数量: {b['total']:,} ({b['total'] / 1e9:.4f}B)",
            f"  词嵌入 {b['token_embedding']:,}  位置嵌入 {b['position_embedding']:,}  "
            f"Transformer块 {b['transformer_blocks']:,}  输出头 {b['output_head']:,}",
            f"推理显存/内存: {self.memory_gb(False):.2f} GB  "
            f"训练内存(含梯度+Adam): {self.memory_gb(True):.2f} GB",
        ]
        fits = self.fits_in_memory(True)
        if fits is not None:
            lines.append("本机训练内存检查: " + ("可行" if fits else "不可行，内存不足"))
        return "\n".join(lines)


# 预设：从小到大。72B 那档参考 Llama-2-70B 的量级，纯配置展示用。
PRESETS = {
    "tiny": ChatConfig(vocab_size=235, dim=64, n_heads=4, n_layers=2,
                       ff_hidden=128, max_seq=96, dtype="float64"),
    "small": ChatConfig(vocab_size=4096, dim=256, n_heads=8, n_layers=6,
                        ff_hidden=1024, max_seq=256, dtype="float32"),
    # 本机 8GB 内存 + 4 核的实测甜点：约 2778 万参数，500 步约 58 分钟。
    # 词表按实际语料（2462）估算；训练时 CharTokenizer 会自动决定真实词表。
    "balanced": ChatConfig(vocab_size=2462, dim=512, n_heads=8, n_layers=8,
                           ff_hidden=2048, max_seq=96, dtype="float32"),
    "medium": ChatConfig(vocab_size=16384, dim=768, n_heads=12, n_layers=12,
                         ff_hidden=3072, max_seq=512, dtype="float32"),
    # 12GB 显存卡的甜点档：约 5.6 亿参数，训练权重+梯度+Adam 约 8.4 GB，
    # 给激活值和 CUDA 上下文留出约 3 GB 余量；seq_len 默认 48，激活值很小。
    "big": ChatConfig(vocab_size=32000, dim=1536, n_heads=12, n_layers=21,
                      ff_hidden=4096, max_seq=1024, dtype="float32"),
    # 24GB 显存卡的甜点档：约 9.3 亿参数，训练权重+梯度+Adam 约 13.9 GB，
    # 给激活值和 CUDA 上下文留出约 10 GB 余量；比 big 大一档、明显快于 large。
    "plus": ChatConfig(vocab_size=32000, dim=2048, n_heads=16, n_layers=20,
                       ff_hidden=5632, max_seq=512, dtype="float32"),
    "large": ChatConfig(vocab_size=32000, dim=4096, n_heads=32, n_layers=32,
                        ff_hidden=11008, max_seq=2048, dtype="float32"),
    "70b": ChatConfig(vocab_size=32000, dim=8192, n_heads=64, n_layers=80,
                      ff_hidden=28672, max_seq=4096, dtype="float32"),
    "72b": ChatConfig(vocab_size=32000, dim=8192, n_heads=64, n_layers=97,
                      ff_hidden=28672, max_seq=4096, dtype="float32"),
}


def get_preset(name):
    if name not in PRESETS:
        raise KeyError(f"未知预设 {name}，可选: {', '.join(PRESETS)}")
    return PRESETS[name]


def list_presets():
    for name, config in PRESETS.items():
        print(f"{name:>8}: {config.n_params / 1e9:8.4f}B  "
              f"训练内存 {config.memory_gb(True):8.2f} GB  "
              f"dtype={config.dtype}")
