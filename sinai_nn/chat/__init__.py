"""纯 NumPy 手写对话模块：字符级 Transformer + 检索增强问答。"""

from .data import CharTokenizer, KnowledgeRetriever, KNOWLEDGE
from .layers import Embedding, LayerNorm, MultiHeadAttention, TransformerBlock
from .model import CharTransformer
from .train import (
    acceptable_generation, generate, load_chat_model, save_chat_model, train_chat_model,
)

__all__ = [
    "CharTokenizer", "KnowledgeRetriever", "KNOWLEDGE",
    "Embedding", "LayerNorm", "MultiHeadAttention", "TransformerBlock",
    "CharTransformer", "generate", "acceptable_generation",
    "load_chat_model", "save_chat_model", "train_chat_model",
]
