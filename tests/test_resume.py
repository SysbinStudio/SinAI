"""断点续训：保存/恢复模型参数、Adam 状态、RNG 和进度。"""

import os
import tempfile
import unittest

import numpy as np

from sinai_nn.chat.data import CharTokenizer, CORPUS
from sinai_nn.chat.model import CharTransformer
from sinai_nn.chat.train import (
    save_checkpoint, train_chat_model,
    _rng_state, _restore_rng, _STOP_EVENT,
)


class TestCheckpointRoundtrip(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer(CORPUS)
        self.model = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                     n_layers=1, ff_hidden=16, max_seq=16)

    def test_rng_state_roundtrip(self):
        rng = np.random.default_rng(42)
        state = _rng_state(rng)  # 先记录状态，再生成期望值
        expected = rng.integers(0, 1000, size=5)

        other = np.random.default_rng(0)
        other.integers(0, 1000, size=3)  # 打乱状态
        _restore_rng(other, state)
        np.testing.assert_array_equal(other.integers(0, 1000, size=5), expected)

    def test_checkpoint_saves_optimizer_state(self):
        from sinai_nn.optim import Adam
        model = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                n_layers=1, ff_hidden=16, max_seq=16)
        optimizer = Adam(model.parameters())
        optimizer.t = 7
        optimizer.m[0][...] = 3.14
        optimizer.v[0][...] = 2.71
        rng = np.random.default_rng(9)

        path = os.path.join(tempfile.gettempdir(), "sinai_ckpt_test.npz")
        try:
            save_checkpoint(path, model, optimizer, 7, rng, 1.5, 1.4, [2.0, 1.8])
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(int(data["step"]), 7)
                self.assertAlmostEqual(float(data["smooth"]), 1.5)
                self.assertAlmostEqual(float(data["best_smooth"]), 1.4)
                np.testing.assert_allclose(data["m0"], 3.14, atol=1e-5)
                np.testing.assert_allclose(data["v0"], 2.71, atol=1e-5)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_final_checkpoint_written_at_last_step(self):
        path = os.path.join(tempfile.gettempdir(), "sinai_final_ckpt_test.npz")
        try:
            model = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                     n_layers=1, ff_hidden=16, max_seq=16)
            train_chat_model(model, self.tokenizer, steps=4, batch_size=2,
                             seq_len=8, verbose=False, save_every=0,
                             final_checkpoint=path)
            self.assertTrue(os.path.exists(path))
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(int(data["step"]), 4)
                self.assertEqual(len(data["history"]), 4)
                self.assertIn("m0", data.files)
                self.assertIn("v0", data.files)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_resume_continues_from_saved_step(self):
        path = os.path.join(tempfile.gettempdir(), "sinai_resume_unit.npz")
        try:
            model1 = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                     n_layers=1, ff_hidden=16, max_seq=16)
            history1 = train_chat_model(model1, self.tokenizer, steps=3, batch_size=2,
                                        seq_len=8, log_every=100, verbose=False,
                                        resume_from=path, save_every=2)
            self.assertEqual(len(history1), 3)

            model2 = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                     n_layers=1, ff_hidden=16, max_seq=16)
            history2 = train_chat_model(model2, self.tokenizer, steps=5, batch_size=2,
                                        seq_len=8, log_every=100, verbose=False,
                                        resume_from=path)
            self.assertEqual(len(history2), 5)
            # 前两步的 loss 必须完全一致（RNG 状态被正确恢复）
            np.testing.assert_allclose(history2[:2], history1[:2], rtol=1e-10)

            # 已完成的断点不应重复训练
            done = train_chat_model(model2, self.tokenizer, steps=2, batch_size=2,
                                    seq_len=8, verbose=False, resume_from=path)
            self.assertEqual(len(done), 2)
        finally:
            if os.path.exists(path):
                os.remove(path)


    def test_stop_signal_saves_checkpoint(self):
        """训练中置位停止事件，应在下一步存盘并提前退出。"""
        path = os.path.join(tempfile.gettempdir(), "sinai_stop_test.npz")
        try:
            model = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                    n_layers=1, ff_hidden=16, max_seq=16)
            # 用一个会中途置位停止事件的哨兵替换 sample_batch
            import sinai_nn.chat.train as train_mod
            original = train_mod.sample_batch
            calls = []

            def sentinel(ids, batch_size, seq_len, rng):
                calls.append(1)
                if len(calls) == 3:
                    _STOP_EVENT.set()
                return original(ids, batch_size, seq_len, rng)

            train_mod.sample_batch = sentinel
            try:
                history = train_chat_model(model, self.tokenizer, steps=100,
                                           batch_size=2, seq_len=8, verbose=False,
                                           resume_from=path, save_every=1000)
            finally:
                train_mod.sample_batch = original
                _STOP_EVENT.clear()

            # 第 3 步置位 → 该步仍完成，第 4 步开头退出，共 3 步
            self.assertEqual(len(history), 3)
            self.assertTrue(os.path.exists(path))
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(int(data["step"]), 3)
                self.assertEqual(len(data["history"]), 3)
        finally:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    unittest.main()
