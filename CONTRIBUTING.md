# 贡献指南（Contributing to SinAI）

欢迎来到 **SinAI**！如果你点开了这个文件，说明你和我一样，对 `import torch` 背后的黑盒感到好奇，想亲手搞清楚每一个矩阵乘法和梯度回传是怎么发生的。

SinAI 是一个**纯 NumPy 手写的神经网络项目**。不依赖任何深度学习框架，从反向传播、多头因果注意力到 Adam 优化器，全部由我们自己实现。目标是跑通模型，更是要打造一份能读懂的 AI 底层解剖学教材。

当前分支说明：

| 分支 | 版本 | 定位 |
| --- | --- | --- |
| `main` | 0.1.0 | 标准版，内置词表与 CrossWOZ 语料 |
| `ce-community` | 0.2.0-ce | 社区版，词表由社区通过 `community/vocab.json` 维护 |

**本文件适用于 `main` 标准版。** 想贡献词表/语料覆盖范围，请转到 `ce-community` 分支，阅读那个分支的 `CONTRIBUTING.md`。

## 你可以贡献什么

从修复 typo 到实现新特性，都欢迎：

### 新手友好

- **文档与注释**：完善代码注释，特别是复杂的反向传播推导（比如多头注意力的梯度计算）。
- **内置知识条目**：向 `sinai_nn/chat/data.py` 的 `BASE_KNOWLEDGE` 添加项目相关的问答。
- **Bug 修复**：无论是错别字、边界崩溃还是回复质量的小问题。
- **测试用例**：本项目每条路由都有回归测试，补一条你踩过的坑很有价值。

### 进阶挑战

- **梯度裁剪**：训练末期 Loss 震荡的缓解手段之一（余弦衰减已落地，梯度裁剪还缺）。
- **FP16 混合精度**：让有限内存下能跑更大的模型。
- **检索增强**：把当前的字符 bigram Jaccard 检索升级为向量检索，提升问答准确率。
- **生成质量**：小模型生成容易拼出不相关内容，欢迎提出可验证的改进方案。
- **GPU 后端优化**：`sinai_nn/backend.py` 已提供**可选 CuPy 后端**，欢迎优化算子、补多卡并行、验证更大模型的显存表现。

### GPU 加速与 CUDA / CuPy

SinAI 默认且始终坚持**纯 NumPy**。为了在有显卡的机器上跑大规模训练，提供了**可选、显式开启**的 CuPy 后端——它不 import 任何深度学习框架，只是把数组运算从 `numpy` 换成一一对应的 `cupy`，反向传播代码一行不改。

```bash
pip install cupy-cuda12x   # 按你的 CUDA 版本选包，见 CuPy 官方安装表
python chat.py train --preset balanced --device gpu
```

- **设计边界**：默认 `cpu`；即使装了 CuPy 也不会自动切 GPU，必须显式 `--device gpu`。没装 CuPy 时用 GPU 会给出清晰报错而不是崩溃。
- **可复现性**：参数初始化仍在 CPU 完成再上传，保存断点/权重时自动拿回 CPU，`.npz` 格式与 CPU 完全兼容。
- **为什么欢迎你贡献**：作者机器无显卡，GPU 路径无法在本机实测，只靠模拟测试覆盖了转换点。有卡的话请来实测、抓 bug、报显存占用、跑 medium/large——这是当前最有价值的贡献之一！
- **贡献方向**：多卡并行、算子融合、CUDA 核函数、FP16 混合精度与 CuPy 配合、`np.memmap` 分片与 GPU 的衔接。核心前向/反向的改动请附数值梯度校验。

### 算力与实验

想用 CI 跑训练？`.github/workflows/` 有三个短时段工作流：`train-manual.yml`（手动选预设跑一段）、`train-smoke.yml`（每周 tiny 试跑 + 全量测试）、`train-relay.yml`（手动分段接力，靠断点 artifact 续训）。每段限时 50 分钟、默认 150 步，避免长时间占用 runner；断点保留 1 天。注意 CI 检出没有 CrossWOZ 语料，词表口径与本地模型不同，checkpoint 不能混用。细节见 README「用 GitHub Actions 训练」。

`config.py` 已经精确计算了从 103K 到 72B 的参数量，并设计了 `np.memmap` 磁盘分片方案。

- 如果你有多卡或大内存服务器，欢迎在 `medium`（1.1 亿）甚至 `large`（53 亿）规模下训练实验，分享 Loss 曲线和调参经验。
- 训练默认每 25 步自动存断点，按 `Ctrl+C` 安全存盘退出，下次加 `--resume checkpoints/chat.resume.npz` 接着跑。
- 训练结束会自动恢复原始 loss 最低点权重（而不是最后一步）；早停默认关闭，`--early-stop-patience N` 可按需开启，但单步 loss 噪声大，做对照实验建议保持固定步数。
- 跑完请把 Loss 曲线、困惑度、硬件配置和耗时发到 Issue——这些实验数据对社区极其宝贵。可用 `python plot_training.py` 从断点直接生成曲线图。

### 词表与语料扩展

这部分是 **CE 社区版**的主场：`ce-community` 分支不内置固定词表，字符表由社区通过 `community/vocab.json` 维护。词表类 PR 请发到那个分支；`main` 保持内置词表稳定，不接收词表替换类改动。

## 如何开始

1. **Fork 并 Clone**：

   ```bash
   git clone https://github.com/SysbinStudio/SinAI.git
   cd SinAI
   ```

2. **环境配置**：

   ```bash
   pip install numpy
   # 可选：有 NVIDIA 显卡且想用 GPU 加速时再装 CuPy
   pip install cupy-cuda12x
   ```

   不装 CuPy 完全不影响开发——默认路径仍是纯 NumPy。

3. **运行测试（极其重要）**：

   作为纯手写的神经网络，**梯度校验是我们的生命线**。提交任何修改前，请先确保测试通过：

   ```bash
   python -m unittest discover -s tests -v
   ```

   `tests/test_sinai_nn.py` 和 `tests/test_chat.py` 里用有限差分法校验解析梯度；如果改动了前向/反向传播逻辑，必须保证这些测试依然 PASS。

4. **本地试跑**：

   ```bash
   python chat.py train --preset tiny --steps 50 --log-every 25
   printf '你好\n1+1\n/quit\n' | python chat_window.py --model checkpoints/chat.npz
   ```

## 提交 Pull Request 的规范

1. **保持纯粹**：请不要引入 PyTorch、TensorFlow 或 JAX。SinAI 的灵魂在于纯 NumPy。唯一例外是**可选的 CuPy 后端**——它只做数组运算的一一替换，不引入 autograd，且默认关闭、不装也能跑；任何让 CuPy 变成必需依赖的改动都会被拒绝。
2. **分支对准**：通用功能 PR 发到 `main`；词表/社区覆盖相关 PR 发到 `ce-community`。文档和代码变更请同步考虑两个分支。
3. **代码风格**：保持简洁、易读。复杂数学公式建议在注释中写出推导过程或参考论文。
4. **描述清晰**：说明你做了什么、为什么，以及对性能或可读性的影响。
5. **更新文档**：新增命令行参数或功能时，同步更新 `README.md`，必要时更新 `CHANGELOG.md` 和 `MODEL_CARD.md`。
6. **测试通过**：PR 描述里附上 `python -m unittest discover -s tests` 的结果，涉及梯度改动时附数值梯度校验结果。

## 常见问题

- **Q: 设备内存只有 8GB，能参与开发吗？**
- **A: 绝对可以！** `tiny`（10 万）和 `small`（690 万）就是为普通设备设计的。本地跑通训练、调试代码，然后提交 PR 即可。

- **Q: 我想加一个 PyTorch 对比实验分支可以吗？**
- **A: 建议不要混入主分支。** 主分支坚持纯 NumPy。想做对比可以 Fork 出去在自己的仓库里进行，我们很乐意在 README 里放上你的对比实验链接。

- **Q: 没显卡 / 装不上 CuPy，能用 GPU 吗？**
- **A: 不能，但完全不影响参与。** 默认 CPU 路径是纯 NumPy，功能完整、测试全过。GPU 只是可选加速。

- **Q: 装了 CuPy，怎么知道 GPU 真的用上了？**
- **A: 启动时会打印 `计算设备：GPU (...)`；也可以用 `python -c "from sinai_nn.backend import is_gpu_available, device_name; print(is_gpu_available(), device_name())"` 查询。没装却强行 `--device gpu` 会得到清晰报错，不会崩。**

- **Q: 更长的回答怎么做到？**
- **A: 生成质量受限于语料和模型规模，不是靠加参数就能解决。想扩展覆盖面，请去 CE 分支贡献词表/语料；想改变生成逻辑，请在 Issue 里先讨论方案。**

## 行为准则

保持友好、包容和极客精神。我们在这里是为了探索 AI 的底层奥秘，而不是争论谁的工具更好。尊重每一位贡献者，无论他们的代码是 10 行还是 1000 行。

---

**OpenAI 靠算力垄断地盘，DeepSeek 靠工程优化开源，而 SinAI，靠的是对数学和代码本质的绝对掌控。**

准备好一起手搓神经网络了吗？去 Issues 里挑一个任务，或者开一个新的 Issue 讨论你的想法。期待你的 PR！
