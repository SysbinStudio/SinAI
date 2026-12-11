"""对话模块的数值梯度校验与冒烟测试。"""

import json
import os
import tempfile
import unittest

import numpy as np

from sinai_nn.chat import (
    CharTokenizer, CharTransformer, KnowledgeRetriever,
    LayerNorm, MultiHeadAttention, TransformerBlock,
    generate, load_chat_model, save_chat_model, train_chat_model,
)
from sinai_nn.chat.data import (
    CORPUS, greeting_reply, is_latin_heavy, retrieve_chat_reply,
)
from sinai_nn.chat.layers import Embedding
from sinai_nn.chat.train import acceptable_generation
from sinai_nn.losses import MSELoss
from sinai_nn.utils import set_seed
from chat import build_answer
from chat_window import Conversation


def finite_diff(param, loss_fn, index, eps=1e-6):
    original = param[index]
    param[index] = original + eps
    high = loss_fn()
    param[index] = original - eps
    low = loss_fn()
    param[index] = original
    return (high - low) / (2.0 * eps)


class TestChatGradients(unittest.TestCase):
    def test_embedding_gradient(self):
        set_seed(0)
        emb = Embedding(10, 4)
        ids = np.array([[1, 2, 3], [4, 5, 1]])
        target = np.random.randn(2, 3, 4)
        loss = MSELoss()
        loss.forward(emb.forward(ids), target)
        emb.backward(loss.backward())

        def fn():
            return loss.forward(emb.forward(ids), target)

        analytic = emb.grads["E"][1, 0]
        numeric = finite_diff(emb.params["E"], fn, (1, 0))
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_layernorm_gradient(self):
        set_seed(1)
        ln = LayerNorm(6)
        x = np.random.randn(3, 4, 6)
        target = np.random.randn(3, 4, 6)
        loss = MSELoss()

        def fn():
            return loss.forward(ln.forward(x), target)

        loss.forward(ln.forward(x), target)
        ln.backward(loss.backward())
        analytic = ln.grads["gamma"].copy()
        numeric = np.array([finite_diff(ln.params["gamma"], fn, (i,)) for i in range(6)])
        self.assertTrue(np.allclose(analytic, numeric, atol=1e-7))

    def test_attention_gradient(self):
        set_seed(2)
        attn = MultiHeadAttention(8, 2)
        x = np.random.randn(2, 5, 8)
        target = np.random.randn(2, 5, 8)
        loss = MSELoss()

        def fn():
            return loss.forward(attn.forward(x), target)

        loss.forward(attn.forward(x), target)
        attn.backward(loss.backward())
        analytic = attn.grads["Wq"].copy()
        numeric = np.zeros_like(analytic)
        for i in range(analytic.shape[0]):
            for j in range(analytic.shape[1]):
                numeric[i, j] = finite_diff(attn.params["Wq"], fn, (i, j))
        self.assertTrue(np.allclose(analytic, numeric, atol=1e-7),
                        f"max diff={np.max(np.abs(analytic - numeric))}")

    def test_transformer_block_gradient(self):
        set_seed(3)
        block = TransformerBlock(8, 2, 16)
        x = np.random.randn(2, 4, 8)
        target = np.random.randn(2, 4, 8)
        loss = MSELoss()

        def fn():
            return loss.forward(block.forward(x), target)

        loss.forward(block.forward(x), target)
        block.backward(loss.backward())
        param = block.ln1.params["gamma"]
        analytic = block.ln1.grads["gamma"].copy()
        numeric = np.array([finite_diff(param, fn, (i,)) for i in range(param.size)])
        self.assertTrue(np.allclose(analytic, numeric, atol=1e-7))


class TestChatEndToEnd(unittest.TestCase):
    def test_retriever(self):
        retriever = KnowledgeRetriever()
        hits = retriever.retrieve("这个模型怎么训练")
        self.assertTrue(hits)
        self.assertIn("python", hits[0][2])

    def test_retriever_rejects_generic_question_frame(self):
        retriever = KnowledgeRetriever()
        # 「是什么 / 怎么样」只是问法，不能让无关主题蹭到 CrossWOZ 模板。
        # 加入编程/英语语料后，「python是什么」「苹果是什么」应命中语义相关的
        # 新条目（不再是空白），但绝不能答成酒店/景点/车型等领域模板。
        crosswoz_markers = ("酒店", "景点", "餐馆", "票价", "车型", "卧室", "酒店")
        for query in ("python是什么？", "苹果是什么？", "天气怎么样？"):
            for _, _, answer in retriever.retrieve(query, top_k=3):
                self.assertFalse(any(marker in answer for marker in crosswoz_markers),
                                 f"{query} 命中了 CrossWOZ 模板：{answer}")
            self.assertIsNone(retrieve_chat_reply(query), query)
        hits = retriever.retrieve("车型是什么？")
        self.assertTrue(hits)
        self.assertIn("车型", hits[0][2])

    def test_common_sense_questions_hit_builtin_knowledge(self):
        """常识问答必须优先命中内置条目，不能被 CrossWOZ 模板抢答。"""
        retriever = KnowledgeRetriever()
        expected = {
            "北京是中国的首都吗": "北京是中国的首都",
            "中国的首都是哪里": "中国的首都是北京",
            "水的化学式是什么": "H₂O",
            "太阳从哪边升起": "东方升起",
            "光速是多少": "299792458",
        }
        for query, fragment in expected.items():
            hits = retriever.retrieve(query, top_k=1)
            self.assertTrue(hits, query)
            self.assertIn(fragment, hits[0][2], query)

    def test_train_generate_save_load(self):
        set_seed(4)
        tokenizer = CharTokenizer(CORPUS)
        model = CharTransformer(tokenizer.vocab_size, dim=16, n_heads=2,
                                n_layers=1, ff_hidden=32, max_seq=24)
        history = train_chat_model(model, tokenizer, steps=3, batch_size=2,
                                   seq_len=12, lr=0.001, log_every=100, verbose=False)
        self.assertEqual(len(history), 3)
        self.assertTrue(all(np.isfinite(h) for h in history))
        text = generate(model, tokenizer, "你好", max_new=5, temperature=0.8, seed=1)
        self.assertIsInstance(text, str)

        path = os.path.join(tempfile.gettempdir(), "sinai_chat_roundtrip.npz")
        save_chat_model(model, tokenizer, path)
        loaded, loaded_tokenizer = load_chat_model(path)
        self.assertEqual(loaded_tokenizer.vocab_size, tokenizer.vocab_size)
        for (_, a, _), (_, b, _) in zip(model.parameters(), loaded.parameters()):
            self.assertTrue(np.allclose(a, b))
        os.remove(path)


class TestOutOfDistributionInput(unittest.TestCase):
    """英文输入不应触发中文字符级模型的乱码生成。"""

    def test_english_greeting(self):
        self.assertEqual(greeting_reply("hello"), "你好呀有什么可以帮你的吗")
        self.assertEqual(greeting_reply("Hi!"), "你好呀有什么可以帮你的吗")
        self.assertIsNone(greeting_reply("你好"))

    def test_latin_heavy_detection(self):
        self.assertTrue(is_latin_heavy("hello"))
        self.assertTrue(is_latin_heavy("hello world"))
        self.assertFalse(is_latin_heavy("你好"))
        # 含中文时仍走正常流程，例如「Python 是什么」
        self.assertFalse(is_latin_heavy("Python 是什么"))

    def test_location_template_filter(self):
        self.assertFalse(acceptable_generation("哺(m店)、水库村店)，周边没关村", query="hello"))
        self.assertTrue(acceptable_generation("推荐附近的烤鸭店", query="附近有什么吃的"))

    def test_build_answer_skips_generation_for_english(self):
        class EmptyRetriever:
            def retrieve(self, query):
                return []

        parts = build_answer("hello", None, None, EmptyRetriever())
        self.assertEqual(parts, [("语料", "你好呀有什么可以帮你的吗")])

    def test_build_answer_does_not_echo_instruction_on_empty_query(self):
        """system 提示词里的行为规范不能被当成答案回显。"""
        class EmptyRetriever:
            def retrieve(self, query):
                return []

        system = ("你是一个谨慎的编程助手 使用工具前先简要说明意图 "
                  "只能访问工作区内的文件 修改文件前要清楚说明将改动什么 用中文回答")
        parts = build_answer("s", None, None, EmptyRetriever(), instruction=system)
        joined = "".join(text for _, text in parts)
        self.assertNotIn("编程助手", joined)
        self.assertNotIn("工作区", joined)


class TestConversationMemory(unittest.TestCase):
    def test_compact_keeps_recent_and_summarizes_old(self):
        convo = Conversation(max_turns=3, keep_recent=2)
        for i in range(8):
            convo.add("user", f"问题{i}是一段比较长的文字")
            convo.add("assistant", f"回答{i}也是一段比较长的文字")
        self.assertTrue(convo.summary)
        self.assertLessEqual(len(convo.turns), 4)
        self.assertIn("问题5", convo.summary)

    def test_context_respects_budget_and_keeps_digest(self):
        convo = Conversation(max_turns=3, keep_recent=2)
        convo.summary = "故宫门票旺季60元"
        convo.add("user", "你好")
        convo.add("assistant", "你好呀")
        text = convo.context(max_chars=30)
        self.assertIn("摘要:", text)
        self.assertLessEqual(len(text), 30)

    def test_history_roundtrip(self):
        convo = Conversation(max_turns=5)
        convo.summary = "旧话题摘要"
        convo.add("user", "今天天气怎么样")
        convo.add("assistant", "我主要回答项目问题")
        restored = Conversation.from_dict(json.loads(json.dumps(convo.to_dict())), max_turns=5)
        self.assertEqual(restored.summary, convo.summary)
        self.assertEqual(restored.turns, convo.turns)


if __name__ == "__main__":
    unittest.main()
