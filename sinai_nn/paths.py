"""项目路径解析：默认路径相对项目根，不受启动目录影响。

从任意目录启动 ``chat_window.py`` / ``chat.py`` / ``run.py`` 时，
``checkpoints/`` 和 ``data/`` 都能按项目根定位。
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(*parts):
    """返回项目根下的绝对路径，parts 为相对路径片段。"""
    return os.path.join(PROJECT_ROOT, *parts)


def resolve_existing(path):
    """加载用：优先按给定路径，找不到时回退到项目根下的同名路径。

    绝对路径原样返回；相对路径若在当前目录不存在，则尝试项目根。
    保留手写 ``--model some/path.npz`` 的兼容性。
    """
    if os.path.isabs(path) or os.path.exists(path):
        return path
    fallback = project_path(path)
    return fallback if os.path.exists(fallback) else path
