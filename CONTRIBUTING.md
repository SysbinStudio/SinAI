# 🤝 贡献指南 (Contributing to SinAI)

欢迎来到 **SinAI**！如果你点开了这个文件，说明你和我一样，对 `import torch` 背后的黑盒感到好奇，渴望掌控每一个矩阵乘法和梯度回传的底层逻辑。

SinAI 是一个**纯 NumPy 手写的神经网络项目**。我们不依赖任何深度学习框架，从反向传播、多头因果注意力到 Adam 优化器，全部由我们亲手打造。我们的目标不仅是跑通模型，更是要打造一份**最优雅的 AI 底层解剖学教材**。

无论你是想学习神经网络底层原理的学生，还是手握算力想跑 72B 模型的大佬，SinAI 都热烈欢迎你的加入！🚀

## 🌟 你可以贡献什么？

我们欢迎任何形式的贡献，从修复 typo 到实现工业级特性：

### 🌱 新手友好 (Good First Issues)
如果你刚开始接触底层深度学习，可以从这里入手：
- **文档与注释**：完善代码注释，特别是复杂的反向传播推导过程（比如多头注意力的梯度计算）。
- **语料扩充**：向 `sinai_nn/chat/data.py` 的 `BASE_CORPUS` 中添加有趣的日常对话或项目知识。
- **Bug 修复**：寻找并修复代码中的小问题。

### 🔥 进阶挑战 (Advanced Challenges)
如果你已经掌握了 NumPy 矩阵运算，欢迎来挑战这些“硬核”特性：
- **训练稳定性优化**：实现 **余弦退火学习率 (Cosine Decay)** 和 **梯度裁剪 (Gradient Clipping)**，解决训练末期的 Loss 震荡问题。（余弦衰减已落地，梯度裁剪还缺，欢迎 PR！）
- **性能与精度**：实现 **FP16 混合精度训练**，让模型在有限内存下跑得更快。
- **检索增强 (RAG)**：将当前的 Jaccard 相似度检索升级为 **FAISS 向量检索**，提升知识库问答的准确率。
- **GPU 后端优化**：`sinai_nn/backend.py` 已提供**可选 CuPy 后端**（默认纯 NumPy，装了 CuPy 加 `--device gpu` 即用）。欢迎优化算子、补多卡并行、验证更大模型的显存表现——详见下方「算力与实验」一节。

### ⚡ GPU 加速与 CUDA / CuPy (Optional GPU Backend)
SinAI 默认且始终坚持**纯 NumPy**。但为了能在有显卡的机器上跑大规模训练，我们提供了一个**可选、显式开启**的 CuPy 后端——它不import任何深度学习框架，只是把数组运算从 `numpy` 换成与之一一对应的 `cupy`，反向传播代码一行不改。

- **怎么用**：
  ```bash
  pip install cupy-cuda12x   # 按你的 CUDA 版本选包，见 CuPy 官方安装表
  python chat.py train --preset balanced --device gpu
  ```
- **设计边界**：默认 `cpu`；即使装了 CuPy 也不会自动切 GPU，必须显式 `--device gpu`。没装 CuPy 时用 GPU 会给出清晰报错而不是崩溃。参数初始化仍在 CPU 完成再上传，保证跨设备可复现；保存断点/权重时自动拿回 CPU，`.npz` 格式与 CPU 完全兼容。
- **为什么欢迎你贡献**：作者只有 8GB 内存、无显卡，**GPU 路径无法在本机实测**，只靠模拟测试覆盖了转换点。有卡的大佬请来实测、抓 bug、报显存占用、跑 medium/large——这是当前最有价值的贡献之一！
- **贡献方向**：多卡并行、算子融合、CUDA 核函数、FP16 混合精度与 CuPy 配合、`np.memmap` 分片与 GPU 的衔接。核心前向/反向的改动请附数值梯度校验。

### 🌍 词表与语料扩展 (CE Community Edition)
**CE 社区版（`ce-community` 分支，版本 0.2.0-ce）的核心设计是：核心代码保持稳定，词表与覆盖范围的扩展交给社区。** 该版本不内置固定词表，字符表完全由社区通过 `community/vocab.json` 维护。

#### 怎么贡献词表
1. **复制模板**：从 `community/vocab_template.json` 复制一份为 `community/vocab.json`。
2. **添加字符**：在 `chars` 里添加单个字符（汉字、标点、字母、数字或符号）。
3. **填写信息**：填好 `source`（语料来源与许可）和 `contributors`。
4. **本地验证**：
   ```bash
   python -m unittest discover -s tests -v
   python chat.py train --steps 50 --log-every 25
   ```
5. **提交 PR**：向 `ce-community` 分支提交 Pull Request，说明新增字符覆盖的场景和语料来源。

#### ⚠️ 贡献规则
- **单字符限制**：`chars` 中每项必须是长度 1 的字符串，不接受词语、空白字符或控制字符（加载器会自动过滤不合法项）。
- **版权合规**：不要提交受版权保护的原始语料，只提交字符表和来源说明。学术/公开语料请注明出处（例如 CrossWOZ 的官方仓库与论文）。
- **性能考量**：扩词表会增大输出头和存储开销（`dim × vocab`），请在 PR 里写明新增字符数量。
- **重训警告**：改了分词器就要重训模型（`python chat.py train`），旧 checkpoint 的字符表与新词表不兼容。

#### 其他贡献
除了词表，以下部分也热烈欢迎 PR：
- 语料转换脚本（如 `prepare_crosswoz.py`）
- 知识库条目（`sinai_nn/chat/data.py` 里的 `BASE_KNOWLEDGE`）
- 测试用例与文档
- *注：核心前向/反向传播的改动，请务必附上数值梯度校验结果。*

### 💻 算力与实验 (Compute & Experiments)
想用 CI 跑训练？`.github/workflows/` 有三个短时段工作流：`train-manual.yml`（手动选预设跑一段）、`train-smoke.yml`（每周 tiny 试跑 + 全量测试）、`train-relay.yml`（手动分段接力，靠断点 artifact 续训）。每段限时 50 分钟、默认 150 步，避免长时间占用 runner；断点保留 1 天。注意 CI 检出没有 CrossWOZ 语料，也没有社区词表，词表口径与本地模型不同，checkpoint 不能混用。

SinAI 的 `config.py` 已经精确计算了从 103K 到 72B 的参数量，并设计了 `np.memmap` 磁盘分片方案。
- 如果你拥有多卡或大内存服务器，欢迎帮我们在 `medium` (110M) 甚至 `large` (5.3B) 规模下进行训练实验，并分享你的 Loss 曲线和调参经验！
- 有显卡的话，用可选 CuPy 后端（`--device gpu`）跑会快得多。训练默认每 25 步自动存断点，按 `Ctrl+C` 会安全存盘退出，下次加 `--resume checkpoints/chat.resume.npz` 接着跑。训练结束会自动恢复原始 loss 最低点权重（而不是最后一步）；早停默认关闭，`--early-stop-patience N` 可按需开启，但单步 loss 噪声大，做对照实验建议保持固定步数。**跑完请把 Loss 曲线、困惑度、硬件配置和耗时发到 Issue 里**——可用 `python plot_training.py` 从断点直接生成曲线图。
- 参考实测（作者的无卡机器，CPU）：`balanced` (2778万) 约 7 秒/步；`medium` (1.1亿) 约 15.8 秒/步。我们非常想知道 GPU 上能快多少！

## 🛠️ 如何开始？

1. **Fork 并 Clone**：
   ```bash
   git clone https://github.com/你的GitHub用户名/SinAI.git
   cd SinAI
   ```
2. **环境配置**：
   我们只需要最纯粹的依赖：
   ```bash
   pip install numpy
   # 可选：有 NVIDIA 显卡且想用 GPU 加速时再装 CuPy
   pip install cupy-cuda12x
   ```
   *不装 CuPy 完全不影响开发——默认路径仍是纯 NumPy。*
3. **运行测试（极其重要！）**：
   作为纯手写的神经网络，**梯度校验是我们的生命线**。在提交任何修改前，请务必确保所有测试通过：
   ```bash
   python -m unittest discover -s tests -v
   ```
   *注：`tests/test_chat.py` 中使用了有限差分法（Finite Difference）校验解析梯度，如果你的修改改变了前向/反向传播逻辑，必须保证这些测试依然 PASS。*

## 📝 提交 Pull Request (PR) 的规范

1. **保持纯粹**：请**不要**引入 PyTorch、TensorFlow 或 JAX。SinAI 的灵魂在于纯 NumPy。唯一的例外是**可选的 CuPy 后端**——它只做数组运算的一一替换，不引入 autograd，且默认关闭、不装也能跑；任何让 CuPy 变成必需依赖的改动都会被拒绝。
2. **代码风格**：保持代码简洁、易读。对于复杂的数学公式，建议在注释中写出推导过程或参考论文。
3. **描述清晰**：在 PR 中说明你做了什么、为什么这么做，以及它如何影响了模型的性能或代码的可读性。
4. **更新文档**：如果你添加了新的命令行参数或功能，请记得同步更新 `README.md`。

## 💡 常见问题

- **Q: 我的设备内存只有 8GB，能参与开发吗？**
- **A: 绝对可以！** 我们的 `tiny` (103K) 和 `small` (6.9M) 模型就是为普通设备设计的。你完全可以在本地跑通训练、调试代码，然后再提交 PR。and作者也是只有8GB内存哦！
- **Q: 我想加一个 PyTorch 的对比实验分支可以吗？**
- **A: 建议不要混入主分支。SinAI 主分支坚持纯 NumPy。如果你想做对比，可以 Fork 出去在自己的仓库里进行，我们非常乐意在 README 里放上你的对比实验链接！**
- **Q: 没显卡 / 装不上 CuPy，能用 GPU 吗？**
- **A: 不能，但完全不影响参与。默认 CPU 路径是纯 NumPy，功能完整、测试全过。GPU 只是可选加速，装不上就老老实实用 CPU——作者的机器也没显卡，大家是一样的。**
- **Q: 装了 CuPy，怎么知道 GPU 真的用上了？**
- **A: 启动时会打印 `计算设备：GPU (...)`；用 `python -c "from sinai_nn.backend import is_gpu_available, device_name; print(is_gpu_available(), device_name())"` 也能查。没装却强行 `--device gpu` 会得到清晰报错，不会崩。**

## 🤝 行为准则

请保持友好、包容和极客精神。我们在这里是为了探索 AI 的底层奥秘，而不是争论谁的工具更好。尊重每一位贡献者，无论他们的代码是只有 10 行还是 1000 行。

---

**OpenAI 靠算力垄断地盘，DeepSeek 靠工程优化开源，而 SinAI，靠的是对数学和代码本质的绝对掌控。**

准备好一起手搓神经网络了吗？去 Issues 里挑一个任务，或者开一个新的 Issue 讨论你的想法吧！期待你的 PR！🍵😎
