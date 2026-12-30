"""SinAI 框架用法：纯 NumPy 手写，PyTorch 风格 API。"""
import numpy as np
from sinai_nn import Linear, ReLU, Sequential, MSELoss, Adam, set_seed

set_seed(42)

# 像搭积木一样定义网络（Module / Linear / ReLU / Sequential）
model = Sequential(Linear(4, 16), ReLU(), Linear(16, 1))
opt = Adam(model.parameters(), lr=0.01)
loss_fn = MSELoss()

x = np.random.randn(32, 4)
y = np.sin(x[:, :1])

for step in range(201):
    model.zero_grad()
    loss = loss_fn.forward(model.forward(x), y)
    model.backward(loss_fn.backward())
    opt.step()
    if step % 50 == 0:
        print(f"step={step} loss={loss:.4f}")
