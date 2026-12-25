"""规模配置、分片存储与对话窗口逻辑测试。"""

import json
import os
import tempfile
import unittest

import numpy as np

from sinai_nn.chat.config import ChatConfig, get_preset, list_presets
from sinai_nn.chat.model import CharTransformer
from sinai_nn.chat.sharding import shard_dir, shard_info, shard_params
from sinai_nn.chat.data import CORPUS, CharTokenizer
from sinai_nn.utils import set_seed


class TestConfig(unittest.TestCase):
    def test_param_count_matches_model(self):
        set_seed(0)
        config = ChatConfig(vocab_size=120, dim=32, n_heads=4,
                            n_layers=3, ff_hidden=64, max_seq=24)
        model = CharTransformer(config.vocab_size, config.dim, config.n_heads,
                                config.n_layers, config.ff_hidden, config.max_seq)
        actual = sum(p.size for _, p, _ in model.parameters())
        self.assertEqual(actual, config.n_params)

    def test_float32_halves_memory(self):
        c64 = ChatConfig(dtype="float64")
        c32 = ChatConfig(dtype="float32")
        self.assertAlmostEqual(c64.memory_gb(False), c32.memory_gb(False) * 2, places=5)
        self.assertEqual(c64.n_params, c32.n_params)

    def test_72b_preset(self):
        config = get_preset("72b")
        self.assertGreaterEqual(config.n_params, 70_000_000_000)
        self.assertLess(config.n_params, 75_000_000_000)
        self.assertFalse(config.fits_in_memory(True))

    def test_presets_increasing(self):
        names = ["tiny", "small", "medium", "big", "plus", "large", "72b"]
        counts = [get_preset(name).n_params for name in names]
        self.assertEqual(counts, sorted(counts))

    def test_big_preset_fits_12gb_gpu(self):
        """big 是 12GB 显存卡甜点档：约 5.6 亿参数，训练约 8.4 GB。"""
        config = get_preset("big")
        self.assertGreater(config.n_params, 500_000_000)
        self.assertLess(config.n_params, 600_000_000)
        self.assertGreater(config.memory_gb(True), 8.0)
        self.assertLess(config.memory_gb(True), 9.5)

    def test_plus_preset_fits_24gb_gpu(self):
        """plus 是 24GB 显存卡甜点档：约 9.3 亿参数，训练约 13.9 GB。"""
        config = get_preset("plus")
        self.assertGreater(config.n_params, 900_000_000)
        self.assertLess(config.n_params, 1_000_000_000)
        self.assertGreater(config.memory_gb(True), 13.0)
        self.assertLess(config.memory_gb(True), 15.0)


class TestSharding(unittest.TestCase):
    def test_shard_roundtrip(self):
        params = [(f"w{i}", np.arange(10 + i, dtype=np.float64)) for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = os.path.join(tmp, "shards")
            manifest = shard_params(params, directory, shard_mb=1)
            self.assertEqual(len(manifest["params"]), 5)
            self.assertEqual(manifest["total_bytes"], sum(p[1].nbytes for p in params))
            with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["total_bytes"], manifest["total_bytes"])
            info = shard_info(directory)
            self.assertGreater(info["shards"], 0)


class TestWindow(unittest.TestCase):
    def test_conversation_context(self):
        from chat_window import Conversation
        conv = Conversation(max_turns=8)
        conv.add("user", "你好")
        conv.add("assistant", "你好呀")
        self.assertIn("你好", conv.context())
        self.assertIn("答:你好呀", conv.context())
        conv.clear()
        self.assertEqual(conv.context(), "")


if __name__ == "__main__":
    unittest.main()
