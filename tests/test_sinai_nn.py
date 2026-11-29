"""手写网络的核心校验：梯度数值检查、多任务反向、训练与保存冒烟测试。"""

import os
import tempfile
import unittest

import numpy as np

from sinai_nn import (
    Adam, BCEWithLogitsLoss, CrossEntropyLoss, Linear, MSELoss,
    MultiTaskNet, ReLU, Sequential, Trainer, load_model, make_datasets,
    save_model, set_seed,
)


def numeric_grad(module, param, loss_fn, x, y, eps=1e-6):
    """中心差分计算某个参数的梯度。"""
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        index = it.multi_index
        original = param[index]
        param[index] = original + eps
        high = loss_fn(module.forward(x), y)
        param[index] = original - eps
        low = loss_fn(module.forward(x), y)
        param[index] = original
        grad[index] = (high - low) / (2.0 * eps)
        it.iternext()
    return grad


class TestCore(unittest.TestCase):
    def test_linear_relu_gradient_check(self):
        set_seed(0)
        linear = Linear(3, 2)
        module = Sequential(linear, ReLU())
        loss = MSELoss()
        x = np.random.randn(4, 3)
        y = np.random.randn(4, 2)

        loss.forward(module.forward(x), y)
        module.backward(loss.backward())
        analytic = linear.grads["W"].copy()
        numeric = numeric_grad(module, linear.params["W"],
                               lambda pred, target: loss.forward(pred, target), x, y)
        self.assertTrue(np.allclose(analytic, numeric, atol=1e-7),
                        f"解析梯度与数值梯度不一致: max diff={np.max(np.abs(analytic - numeric))}")

    def test_loss_gradients(self):
        set_seed(1)
        z = np.random.randn(5, 3)
        y_binary = np.random.randint(0, 2, size=(5, 1)).astype(np.float64)
        bce = BCEWithLogitsLoss()
        bce.forward(z[:, :1], y_binary)
        dbce = bce.backward()

        def bce_fn(pred, target):
            return BCEWithLogitsLoss().forward(pred, target)

        # numeric_grad 需要一个 forward 原样返回输入的模块
        class Identity:
            def forward(self, value):
                return value

        bce_numeric = numeric_grad(Identity(), z[:, :1], bce_fn, z[:, :1], y_binary)
        self.assertTrue(np.allclose(dbce, bce_numeric, atol=1e-7))

        labels = np.array([0, 1, 2, 1, 0])
        ce = CrossEntropyLoss()
        ce.forward(z, labels)
        dce = ce.backward()

        def ce_fn(pred, target):
            return CrossEntropyLoss().forward(pred, target)

        ce_numeric = np.zeros_like(z)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                eps = 1e-6
                original = z[i, j]
                z[i, j] = original + eps
                high = ce_fn(z, labels)
                z[i, j] = original - eps
                low = ce_fn(z, labels)
                z[i, j] = original
                ce_numeric[i, j] = (high - low) / (2.0 * eps)
        self.assertTrue(np.allclose(dce, ce_numeric, atol=1e-7))


class TestMultiTask(unittest.TestCase):
    def test_forward_shapes_and_shared_gradients(self):
        set_seed(2)
        model = MultiTaskNet(n_features=4, head_outputs=(1, 1, 3), hidden=8, head_hidden=6)
        x = np.random.randn(5, 4)
        targets = [np.random.randn(5, 1),
                   np.random.randint(0, 2, 5),
                   np.random.randint(0, 3, 5)]
        losses = [MSELoss(), BCEWithLogitsLoss(), CrossEntropyLoss()]

        for task_id in range(3):
            logits = model.forward(x, task_id)
            self.assertEqual(logits.shape[-1], model.head_outputs[task_id])

        model.zero_grad()
        for task_id in range(3):
            logits = model.forward(x, task_id)
            losses[task_id].forward(logits, targets[task_id])
            model.backward(losses[task_id].backward(), task_id)

        shared_grad = model.trunk[0].grads["W"]
        self.assertTrue(np.any(np.abs(shared_grad) > 0), "共享主干应当收到三个任务的梯度")

    def test_training_and_save_load(self):
        set_seed(3)
        train_sets, test_sets = make_datasets(n_samples=240, seed=7)
        model = MultiTaskNet(n_features=4, head_outputs=(1, 1, 3), hidden=16, head_hidden=12)
        losses = [MSELoss(), BCEWithLogitsLoss(), CrossEntropyLoss()]
        optimizer = Adam(model.parameters(), lr=0.01)
        trainer = Trainer(model, losses, optimizer)
        history = trainer.train(train_sets, test_sets, epochs=12, batch_size=32,
                                log_every=100, verbose=False)

        self.assertEqual(len(history), 12)
        self.assertTrue(np.isfinite(history[-1]["score"]))
        val = trainer.evaluate(test_sets)
        self.assertLess(val[0]["metric"], 1.0)
        self.assertGreater(val[1]["metric"], 0.65)
        self.assertGreater(val[2]["metric"], 0.40)

        path = os.path.join(tempfile.gettempdir(), "sinai_nn_roundtrip.npz")
        save_model(model, path)
        snapshot = {name: param.copy() for name, param, _ in model.parameters()}
        for _, param, _ in model.parameters():
            param[...] += 1.0
        load_model(model, path)
        for name, param, _ in model.parameters():
            self.assertTrue(np.allclose(param, snapshot[name]))
        os.remove(path)


if __name__ == "__main__":
    unittest.main()
