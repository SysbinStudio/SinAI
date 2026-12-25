"""项目路径解析：默认路径相对项目根，不受启动目录影响。

源码检出时，从任意目录启动 ``chat_window.py`` / ``chat.py`` / ``run.py``，
``checkpoints/`` 和 ``data/`` 都能按项目根定位。
以 pip 包形式安装到 site-packages 后没有源码树，改为按当前工作目录定位，
这样在任意目录运行 ``sinai`` 命令都会读写该目录下的模型与数据。
"""

import os

_SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = (
    _SOURCE_ROOT
    if os.path.isfile(os.path.join(_SOURCE_ROOT, "pyproject.toml"))
    else os.getcwd()
)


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
