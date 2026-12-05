"""可选 CuPy 后端：装了 CuPy 可用 GPU，否则退回 NumPy。

设计原则：
1. **默认 CPU**。不装 CuPy、不显式开启时行为与纯 NumPy 完全一致。
2. **显式 opt-in**。即使装了 CuPy，也要 ``set_device("gpu")`` 或
   ``python chat.py train --device gpu`` 才启用。这样测试与默认路径零风险。
3. **单一代理**。``xp`` 是一个代理对象，属性访问转发到当前后端；
   切换设备时所有已 import 的模块自动跟随，无需逐个重新赋值。

对外 API：
- ``xp``        —— 当前数组模块（numpy 或 cupy），用于张量运算
- ``asarray``   —— 把数据送到当前设备（CPU 输入 → GPU 参数）
- ``to_numpy``  —— 把数据拿回 CPU，供 np.savez / rng.choice / 字符串处理使用
- ``set_device`` / ``get_device`` / ``is_gpu_available`` / ``device_name``
"""

import numpy as np

try:
    import cupy as cp
except ImportError:  # 没装 CuPy —— 绝大多数情况
    cp = None


class _ArrayModule:
    """把属性访问转发到当前后端的轻量代理。

    不用 ``xp = np`` 直接绑定，是因为那样切换设备时已 import 的模块
    仍持有旧引用。代理对象引用恒定，内部 ``_module`` 可变。
    """

    def __init__(self):
        self._use_gpu = False
        self._module = np

    def _activate(self, use_gpu):
        if use_gpu and cp is None:
            raise RuntimeError(
                "未安装 CuPy，无法启用 GPU。请先 pip install cupy-cuda12x "
                "（按你的 CUDA 版本选择包），或去掉 --device gpu。"
            )
        self._use_gpu = bool(use_gpu)
        self._module = cp if self._use_gpu else np

    def __getattr__(self, name):
        # np.ndarray 等类型属性也通过这里转发（cupy 有对应类型）
        return getattr(self._module, name)

    def __repr__(self):
        return f"<ArrayModule {'cupy' if self._use_gpu else 'numpy'}>"


xp = _ArrayModule()


def is_gpu_available():
    """本机是否装了 CuPy（不代表一定能用，还要看驱动与显卡）。"""
    return cp is not None


def get_device():
    """当前设备：'cpu' 或 'gpu'。"""
    return "gpu" if xp._use_gpu else "cpu"


def device_name():
    """给日志/横幅用的可读设备名。"""
    if xp._use_gpu and cp is not None:
        try:
            return f"GPU ({cp.cuda.get_device_name(0)})"
        except Exception:
            return "GPU (CuPy)"
    return "CPU (NumPy)"


def set_device(device):
    """切换计算设备。device: 'cpu' | 'gpu'。"""
    device = str(device).lower()
    if device not in ("cpu", "gpu"):
        raise ValueError(f"未知设备 {device!r}，只接受 'cpu' 或 'gpu'")
    xp._activate(device == "gpu")
    return get_device()


def asarray(value, dtype=None):
    """把数据送到当前设备。CPU 输入会被上传到 GPU；已是当前设备则零拷贝。"""
    if dtype is None:
        return xp.asarray(value)
    return xp.asarray(value, dtype=dtype)


def to_numpy(value):
    """把数据拿回 CPU 的 numpy 数组，供 IO / RNG / 字符串处理使用。"""
    if cp is not None and isinstance(value, cp.ndarray):
        return cp.asnumpy(value)
    return np.asarray(value)


def is_gpu_array(value):
    return cp is not None and isinstance(value, cp.ndarray)
