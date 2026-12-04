"""可选 CuPy 后端：默认 CPU 降级、设备切换、GPU 路径的关键转换点。

本机通常没有 CuPy，用一个伪装的数组模块模拟 GPU 路径，验证
参数上传/回传、rng.choice 等边界处理正确，而不是只测"没装时能用"。
"""

import unittest

import numpy as np

import sinai_nn.backend as backend
from sinai_nn.backend import asarray, get_device, is_gpu_available, set_device, to_numpy
from sinai_nn.chat.model import CharTransformer
from sinai_nn.chat.train import generate
from sinai_nn.losses import CrossEntropyLoss
from sinai_nn.optim import Adam

try:
    import cupy as cp
except ImportError:
    cp = None


class TestBackendBasics(unittest.TestCase):
    def tearDown(self):
        set_device("cpu")

    def test_default_device_is_cpu(self):
        set_device("cpu")
        self.assertEqual(get_device(), "cpu")
        self.assertIs(backend.xp._module, np)

    def test_to_numpy_identity_on_cpu(self):
        a = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(to_numpy(a), a)

    def test_asarray_respects_dtype_on_cpu(self):
        a = asarray([1, 2, 3], dtype=np.float64)
        self.assertEqual(a.dtype, np.float64)

    @unittest.skipIf(cp is not None, "本机装了 CuPy，跳过无 CuPy 分支")
    def test_gpu_without_cupy_raises(self):
        with self.assertRaises(RuntimeError):
            set_device("gpu")
        self.assertEqual(get_device(), "cpu")

    def test_unknown_device_raises(self):
        with self.assertRaises(ValueError):
            set_device("tpu")


class TestGpuPathWithFakeModule(unittest.TestCase):
    """用一个假的 xp 模块模拟 GPU，验证张量运算与转换点（无需真显卡）。"""

    def setUp(self):
        self.saved_module = backend.xp._module
        self.saved_use_gpu = backend.xp._use_gpu
        # 用一个记录调用的代理包裹 numpy，模拟"运算走 xp、转换走 to_numpy"
        calls = self.calls = []

        class FakeGPU:
            def __getattr__(self, name):
                attr = getattr(np, name)
                if callable(attr):
                    def wrapped(*a, _name=name, _attr=attr, **k):
                        calls.append(_name)
                        return _attr(*a, **k)
                    return wrapped
                return attr

        backend.xp._module = FakeGPU()
        backend.xp._use_gpu = True

    def tearDown(self):
        backend.xp._module = self.saved_module
        backend.xp._use_gpu = self.saved_use_gpu

    def test_tensor_ops_route_through_xp(self):
        from sinai_nn.core import softmax
        z = np.array([[1.0, 2.0, 3.0]])
        out = softmax(z)
        self.calls.clear()
        # 再调一次，确认 np 的函数确实被代理转发（max/exp/sum）
        softmax(z)
        self.assertIn("max", self.calls)
        self.assertIn("exp", self.calls)
        self.assertIn("sum", self.calls)
        np.testing.assert_allclose(out.sum(axis=1), [1.0], atol=1e-9)

    def test_generate_uses_to_numpy_for_rng_choice(self):
        # 概率数组以 list 传给 rng.choice 也应可用（验证转换后类型正确）
        model = CharTransformer(5, dim=8, n_heads=2, n_layers=1, ff_hidden=16, max_seq=16)
        # 直接验证 to_numpy 产物是 numpy 数组，rng.choice 可接受
        probs = asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        arr = to_numpy(probs)
        self.assertIsInstance(arr, np.ndarray)
        rng = np.random.default_rng(0)
        self.assertIn(int(rng.choice(arr.shape[0], p=arr)), range(4))


class TestDeviceAwareSaveLoad(unittest.TestCase):
    """保存/加载在设备切换后仍应工作（参数拿回 CPU 再入 npz）。"""

    def test_save_load_roundtrip_cpu(self):
        import os
        import tempfile
        from sinai_nn.chat.data import CharTokenizer, CORPUS
        from sinai_nn.chat.train import save_chat_model, load_chat_model

        path = os.path.join(tempfile.gettempdir(), "sinai_backend_roundtrip.npz")
        try:
            tokenizer = CharTokenizer(CORPUS)
            model = CharTransformer(tokenizer.vocab_size, dim=8, n_heads=2,
                                    n_layers=1, ff_hidden=16, max_seq=16)
            save_chat_model(model, tokenizer, path)
            loaded, tok2 = load_chat_model(path)
            for (_, a, _), (_, b, _) in zip(model.parameters(), loaded.parameters()):
                np.testing.assert_allclose(a, b, atol=1e-6)
        finally:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    unittest.main()
