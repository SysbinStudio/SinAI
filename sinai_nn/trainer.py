"""训练循环：多任务轮流取样、梯度累加、一次统一更新。"""

import numpy as np

from .core import sigmoid
from .data import DataLoader


class Trainer:
    def __init__(self, model, losses, optimizer, task_weights=None):
        self.model = model
        self.losses = losses
        self.optimizer = optimizer
        self.weights = np.array(task_weights if task_weights is not None else [1.0] * len(losses),
                                dtype=np.float64)

    @staticmethod
    def predict_from_logits(logits, task_id):
        """把原始输出翻译成任务预测。任务 0 直接是回归值。"""
        if task_id == 0:
            return np.asarray(logits, dtype=np.float64)
        if task_id == 1:
            return (sigmoid(logits) >= 0.5).astype(np.int64).reshape(-1)
        return np.argmax(logits, axis=1)

    def evaluate(self, datasets, batch_size=256):
        """返回每个任务的 {'loss': ..., 'metric': ...}。"""
        results = []
        for task_id, (x, y) in enumerate(datasets):
            logits_list, target_list = [], []
            loss_sum = 0.0
            loader = DataLoader(x, y, batch_size, shuffle=False)
            for xb, yb in loader.batches():
                logits = self.model.forward(xb, task_id)
                loss_sum += self.losses[task_id].forward(logits, yb) * len(xb)
                logits_list.append(logits)
                target_list.append(yb)

            logits = np.concatenate(logits_list, axis=0)
            target = np.concatenate(target_list, axis=0)
            pred = self.predict_from_logits(logits, task_id)
            if task_id == 0:
                metric = float(np.sqrt(np.mean((pred - target.reshape(pred.shape)) ** 2)))
            else:
                metric = float(np.mean(pred == target.reshape(-1)))

            results.append({"loss": loss_sum / len(x), "metric": metric})
        return results

    def train(self, train_sets, test_sets, epochs=60, batch_size=64,
              log_every=5, verbose=True):
        """训练并返回历史记录；结束时模型权重恢复到验证得分最好的一轮。"""
        n_tasks = len(self.losses)
        best_score = float("inf")
        best_params = None
        history = []

        for epoch in range(1, int(epochs) + 1):
            self.model.zero_grad()
            train_losses = [0.0] * n_tasks
            n_batches = 0

            # 三个任务都把自己的梯度累加到同一套参数上
            for task_id, (x, y) in enumerate(train_sets):
                loader = DataLoader(x, y, batch_size, seed=1000 + task_id, shuffle=True)
                for xb, yb in loader.batches():
                    logits = self.model.forward(xb, task_id)
                    raw_loss = self.losses[task_id].forward(logits, yb)
                    dlogits = self.losses[task_id].backward()
                    self.model.backward(dlogits * self.weights[task_id], task_id)
                    train_losses[task_id] += raw_loss * len(xb)
                    n_batches += 1

            # 把累加的梯度平均到 batch 数，避免学习率随数据集大小漂移
            for _, _, grad in self.model.parameters():
                grad /= max(n_batches, 1)
            self.optimizer.step()

            val = self.evaluate(test_sets, batch_size)
            score = float(sum(self.weights[t] * val[t]["loss"] for t in range(n_tasks)))
            if score < best_score:
                best_score = score
                best_params = {name: param.copy() for name, param, _ in self.model.parameters()}

            history.append({
                "epoch": epoch,
                "train_loss": [train_losses[t] / len(train_sets[t][0]) for t in range(n_tasks)],
                "val": val,
                "score": score,
            })

            if verbose and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                parts = []
                for task_id in range(n_tasks):
                    parts.append(f"t{task_id}={val[task_id]['loss']:.4f}/"
                                 f"{val[task_id]['metric']:.3f}")
                print(f"epoch {epoch:03d}/{epochs:03d}  score={score:.4f}  "
                      + "  ".join(parts))

        if best_params is not None:
            for name, param, _ in self.model.parameters():
                param[...] = best_params[name]
        self.model.zero_grad()
        return history
