"""sinai_nn：纯 NumPy 手写、共享主干的多任务神经网络。"""

__version__ = "0.2.0-ce"

from .core import Linear, Module, ReLU, Sigmoid, Sequential, Tanh, sigmoid, softmax
from .data import DataLoader, make_datasets
from .losses import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from .model import MultiTaskNet
from .optim import Adam, SGD
from .trainer import Trainer
from .utils import load_model, save_model, set_seed

__all__ = [
    "Linear", "Module", "ReLU", "Sigmoid", "Sequential", "Tanh",
    "sigmoid", "softmax", "DataLoader", "make_datasets",
    "BCEWithLogitsLoss", "CrossEntropyLoss", "MSELoss",
    "MultiTaskNet", "Adam", "SGD", "Trainer", "load_model", "save_model", "set_seed",
]
