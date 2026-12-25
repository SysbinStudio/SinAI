"""断点续训：保存/恢复模型参数、Adam 状态、RNG 和进度。"""

import os
import tempfile
import unittest

import numpy as np

from sinai_nn.chat.data import CharTokenizer, CORPUS
from sinai_nn.chat.model import CharTransformer
from sinai_nn.chat.train import (
    early_stop_state, save_checkpoint, train_chat_model,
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

    def test_sigint_without_resume_saves_real_step_not_fake_completion(self):
        """无 --resume 时 Ctrl+C 也必须存真实断点，且不能写假完成断点。

        对应线上事故：启动未传 --resume，看门狗发 SIGINT 后安全停止分支
        因 ``resume_from=None`` 什么都没写，段末又写了一份 step=1000 的
        假完成断点，导致续训误判为已跑完。
        """
        from unittest import mock
        import sinai_nn.chat.train as train_mod

        path = os.path.join(tempfile.gettempdir(), "sinai_sigint_ckpt_test.npz")
        final = os.path.join(tempfile.gettempdir(), "sinai_sigint_final_test.npz")
        real_sample = train_mod.sample_batch
        calls = {"n": 0}

        def sample_then_stop(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:  # 第 3 步采样时触发停止 → 当前步跑完后退出
                _STOP_EVENT.set()
            return real_sample(*args, **kwargs)

        try:
            model = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                     n_layers=1, ff_hidden=16, max_seq=16)
            with mock.patch.object(train_mod, "sample_batch", side_effect=sample_then_stop):
                train_chat_model(model, self.tokenizer, steps=10, batch_size=2,
                                 seq_len=8, verbose=False, save_every=0,
                                 final_checkpoint=final)
            # 中断断点写到了 final_checkpoint（无 resume 时的回退目标）
            self.assertTrue(os.path.exists(path) or os.path.exists(final))
            target = path if os.path.exists(path) else final
            with np.load(target, allow_pickle=False) as data:
                saved_step = int(data["step"])
                self.assertGreaterEqual(saved_step, 2)  # 确实跑了并中途停止
                self.assertLess(saved_step, 10)          # 真实步数，不是假完成 10
            # 绝不能留下标记为跑满 10 步的假完成断点
            if os.path.exists(final):
                with np.load(final, allow_pickle=False) as data:
                    self.assertLess(int(data["step"]), 10)
        finally:
            _STOP_EVENT.clear()
            for p in (path, final):
                if os.path.exists(p):
                    os.remove(p)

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


class TestEarlyStopping(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer(CORPUS)
        self.model = CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                                     n_layers=1, ff_hidden=16, max_seq=16)

    def new_model(self):
        return CharTransformer(self.tokenizer.vocab_size, dim=8, n_heads=2,
                               n_layers=1, ff_hidden=16, max_seq=16)

    def test_state_tracks_raw_loss_improvement(self):
        best, stale, improved = early_stop_state(3.0, float("inf"), 0, 5)
        self.assertTrue(improved)
        self.assertEqual((best, stale), (3.0, 0))

        best, stale, improved = early_stop_state(3.1, best, stale, 5)
        self.assertFalse(improved)
        self.assertEqual((best, stale), (3.0, 1))

        best, stale, improved = early_stop_state(2.9, best, stale, 5)
        self.assertTrue(improved)
        self.assertEqual((best, stale), (2.9, 0))

        # 微小波动不算创新低，避免噪声反复清零计数器
        self.assertFalse(early_stop_state(2.9 + 1e-13, 2.9, 0, 5)[2])
        # patience=0 关闭早停：记录最低值但不累计停滞
        self.assertEqual(early_stop_state(9.0, 2.9, 0, 0)[:2], (2.9, 0))

    def test_early_stop_saves_and_restores_best_weights(self):
        path = os.path.join(tempfile.gettempdir(), "sinai_early_stop_test.npz")
        try:
            history = train_chat_model(self.model, self.tokenizer, steps=60,
                                       batch_size=2, seq_len=8, verbose=False,
                                       resume_from=path, save_every=1000,
                                       early_stop_patience=5)
            self.assertLess(len(history), 60)  # 确实提前停了
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(int(data["step"]), len(history))
                self.assertAlmostEqual(float(data["best_raw"]), min(history), places=9)
                self.assertEqual(int(data["best_raw_step"]), int(np.argmin(history)) + 1)
                self.assertIn("bp0", data.files)
                # 早停后模型里就是最低点权重，与主权重一致
                from sinai_nn.backend import to_numpy
                np.testing.assert_allclose(
                    to_numpy(list(self.model.parameters())[0][1]), data["bp0"], rtol=1e-10)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_resume_keeps_best_snapshot(self):
        path = os.path.join(tempfile.gettempdir(), "sinai_early_resume_test.npz")
        try:
            first = train_chat_model(self.new_model(), self.tokenizer, steps=60,
                                     batch_size=2, seq_len=8, verbose=False,
                                     resume_from=path, save_every=1000,
                                     early_stop_patience=5)
            self.assertLess(len(first), 60)
            with np.load(path, allow_pickle=False) as data:
                expected_best = float(data["best_raw"])
                self.assertIn("bp0", data.files)

            # 从早停断点恢复：stale 计数被继承，快照被读回，不会丢最低点信息
            model2 = self.new_model()
            history2 = train_chat_model(model2, self.tokenizer, steps=200,
                                        batch_size=2, seq_len=8, verbose=False,
                                        resume_from=path, early_stop_patience=5)
            self.assertGreater(len(history2), len(first))
            with np.load(path, allow_pickle=False) as data:
                self.assertLessEqual(float(data["best_raw"]), expected_best)
                self.assertIn("bp0", data.files)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_patience_zero_runs_all_steps(self):
        history = train_chat_model(self.new_model(), self.tokenizer, steps=6,
                                   batch_size=2, seq_len=8, verbose=False,
                                   early_stop_patience=0)
        self.assertEqual(len(history), 6)

    def test_run_full_but_restore_raw_best_weights(self):
        """默认关闭早停：跑满步数，但交付的是原始 loss 最低点权重。"""
        path = os.path.join(tempfile.gettempdir(), "sinai_raw_best_test.npz")
        try:
            model = self.new_model()
            history = train_chat_model(model, self.tokenizer, steps=12, batch_size=2,
                                       seq_len=8, verbose=False, early_stop_patience=0,
                                       final_checkpoint=path)
            self.assertEqual(len(history), 12)
            with np.load(path, allow_pickle=False) as data:
                self.assertIn("bp0", data.files)
                self.assertAlmostEqual(float(data["best_raw"]), min(history), places=9)
                from sinai_nn.backend import to_numpy
                np.testing.assert_allclose(
                    to_numpy(list(model.parameters())[0][1]), data["bp0"], rtol=1e-10)
        finally:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    unittest.main()
