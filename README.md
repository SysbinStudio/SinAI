# SinAI — 纯 NumPy 手写神经网络

**两个模型，一套手写积木**：

1. **多任务网络**：一个网络同时做回归、二分类、三分类；
2. **对话模型**：字符级 Transformer 负责接话，检索知识库负责有依据地回答事实问题。

不依赖 PyTorch / TensorFlow / JAX / autograd，连反向传播、注意力、损失函数、优化器都是手写的，只用到 NumPy 的矩阵乘法和随机数。

当前版本：`0.1.0`。另有 **CE 社区版**（分支 `ce-community`，版本 `0.2.0-ce`）：不内置词表，词表与语料扩展交给社区贡献，详见该分支的 `CONTRIBUTING.md`。想参与开发？看 [贡献指南](CONTRIBUTING.md)（通用功能提给 `main`，词表/社区覆盖提给 `ce-community`）。

---

## 以 Python 包安装（`package` 分支）

```bash
pip install .                 # 安装为 sinai 包
pip install -e .              # 开发模式（改代码即时生效）
pip install ".[gpu]"          # 额外安装 CuPy（CUDA 12，用于 --device gpu）
```

安装后可用统一命令，原仓库根目录脚本（`python chat.py ...` 等）保持完全兼容：

| 命令 | 对应脚本 |
| --- | --- |
| `sinai` | `chat.py`（`train` / `ask` / `reason` / `window`） |
| `sinai-api` | `api_server.py`（HTTP / OpenAI 兼容 API） |
| `sinai-gui` | `chat_window.py`（桌面对话窗口） |
| `sinai-run` | `run.py`（多任务网络） |
| `sinai-distill` / `sinai-distill-cot` / `sinai-plot` / `sinai-prepare-crosswoz` | 同名根目录脚本 |

包安装后 `checkpoints/` 与 `data/` 按**当前工作目录**定位：把模型权重与数据放进运行目录，再执行 `sinai ask "你好"` 即可；源码检出运行时仍按项目根定位，行为不变。

---

## 快速开始

```bash
# 只需要 NumPy（不是深度学习框架）
pip install numpy

# —— 多任务网络 ——
python run.py train          # 训练 60 轮，保存验证得分最好的权重
python run.py eval           # 测试集评估
python run.py demo           # 看预测样例

# —— 对话模型 ——
python chat.py train --steps 1200  # 训练字符级对话模型（仓库已带训练好的权重）
python chat.py ask "什么是反向传播" # 问一句就走

# —— 语料：thu-coai/CrossWOZ ——
python prepare_crosswoz.py         # 从 data/crosswoz/train.json.zip 重建语料与知识库

# —— 命令行对话窗口（推荐）——
python chat_window.py              # 多轮上下文 + 历史 + 斜杠命令
# 或：python chat.py window
# Windows 也可双击 start_chat.bat（脚本里的 Python 路径按本机改一下）

# —— HTTP API（让别的程序调用小AI）——
python api_server.py               # 默认只监听 127.0.0.1:8000
curl http://127.0.0.1:8000/health

# —— 模型规模 ——
python -c "from sinai_nn.chat.config import list_presets; list_presets()"

# 全部测试：解析梯度 vs 数值梯度、训练、规模配置、窗口逻辑
python -m unittest discover -s tests -v
```

自定义训练：

```bash
python run.py train --epochs 100 --batch-size 32 --lr 0.005 \
  --hidden 96 --head-hidden 48 --optimizer sgd --weights 1 1 1
python chat.py train --steps 1500 --dim 96 --heads 4 --layers 3 --lr 0.002
python chat_window.py --temperature 0.6 --context-turns 20
```

更多文档：[模型卡](MODEL_CARD.md)（能力边界与局限）、[更新记录](CHANGELOG.md)。

---

## 模型规模：从 103K 到 72B

配置系统在 `sinai_nn/chat/config.py`，参数量公式和真实模型**严格对齐**（测试里有断言）。

| 预设 | 参数量 | dtype | 训练内存 | 作者机器 |
| --- | --- | --- | --- | --- |
| tiny（旧词表 235） | 103,019 | float64 | < 0.01 GB | 预设口径 |
| **当前 CrossWOZ 模型**（词表 2462） | **390,302** | float64 | ~0.01 GB | ✅ 实际在跑 |
| small | 6.9M | float32 | 0.10 GB | ✅ |
| balanced | 27.8M | float32 | 0.41 GB | ✅ 当前模型口径 |
| medium | 110.6M | float32 | 1.65 GB | ⚠️ 勉强 |
| **big** | **562.6M** | float32 | **8.38 GB** | 12G 显存卡甜点档 |
| **plus** | **929.4M** | float32 | **13.85 GB** | 24G 显存卡甜点档 |
| large | 5.30B | float32 | 79 GB | ❌ |
| 70b | 59.62B | float32 | 888 GB | ❌ |
| **72b** | **72.17B** | float32 | **1075 GB** | ❌ |

```python
from sinai_nn.chat.config import get_preset
c = get_preset("72b")
print(c.summary())
print(c.fits_in_memory())   # False —— 明确告诉你内存不够
```

**「架构支持」不等于「作者机器能跑」。** 72B 配置能精确计算参数量、能生成配置、能用 `np.memmap` 分片放到磁盘（`sinai_nn/chat/sharding.py`），但要实际训练需要约 1TB 内存和多机多卡。作者机器 7.9 GB 内存，实际跑的是 39 万参数的 CrossWOZ 模型（tiny 预设是旧词表口径）。

`ChatConfig` 的 `dtype` 可切 `float32` / `float64`，`CharTransformer` 会自动转换全部参数和梯度，内存直接减半。

### 实测训练速度与断点续训

`chat.py train` 支持规模预设（`--preset`），预设值可被命令行参数单独覆盖，例如 `--preset balanced --layers 6`。作者机器（8GB / 4 核，batch=16、seq=48）实测：

| 预设 | 参数量 | 训练内存 | 速度 | 500 步耗时 |
| --- | --- | --- | --- | --- |
| tiny | 39 万 | <0.01 GB | 0.01s/步 | 秒级 |
| balanced | **2778 万** | 0.41 GB | 7.0s/步（单核约 12.5s） | 约 58 分钟 |
| medium | 1.1 亿 | 1.65 GB | 15.8s/步 | 5+ 小时 |

单核心训练（风扇友好）：命令前加 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`。

长训练默认每 25 步存断点，中断后可接着跑：

```bash
python chat.py train --preset balanced --steps 500 \
  --resume checkpoints/chat.resume.npz \
  --output checkpoints/chat_balanced.npz
```

**随时按 `Ctrl+C` 安全停止**：程序捕获信号，把最新一步存成断点再退出。强杀进程则最多丢到上一个存档点。断点含模型参数、Adam 一阶/二阶矩、RNG 状态和步数，恢复后学习率按**新的总步数**重算余弦曲线。`--save-every` 可调间隔，设 0 关闭。

**最低点权重（默认）**：训练跑满设定步数后，程序会把**原始 loss 最低点**的权重恢复到模型并保存，而不是最后一步的权重——作者数据里 800 步训练的第 686 步 loss 1.996 是全程最低，最终交付的就是这一步的权重。最低点快照同时写进断点的 `bp{i}` 字段，断点体积约增加一个模型。

**早停（默认关闭）**：`--early-stop-patience N` 可让原始 loss 连续 N 步没创新低时提前停止，结束时同样恢复最低点权重。作者数据里 N=50 会在第 303 步误停（当时最低 2.6849 @ 253 步），因为 1.996 是突然出现的单点低值，在线规则无法预知；单步 loss 噪声大，一般不建议开启。

训练曲线可用 `plot_training.py` 从断点直接画出来（纯 NumPy，不需要 matplotlib）：

```bash
python plot_training.py --data checkpoints/chat.resume.npz --out data/training_curves.html
```

生成单文件 HTML：Loss / PPL 双轴、悬停看每步数值、可调平滑窗口、可导出 SVG。

### 可选 GPU 加速（CuPy）

默认始终是**纯 NumPy**。额外提供**可选、显式开启**的 CuPy 后端：只把数组运算从 `numpy` 换成一一对应的 `cupy`，反向传播代码不改，不引入任何深度学习框架。

```bash
pip install cupy-cuda12x          # 按你的 CUDA 版本选包
python chat.py train --preset balanced --device gpu
python chat_window.py --device gpu
```

- 不装 CuPy、或不加 `--device gpu` 时行为与纯 NumPy 完全一致；装了也不会自动切 GPU。
- 没装却强开 GPU 会给清晰报错并退出。用 `python -c "from sinai_nn.backend import is_gpu_available, device_name; print(is_gpu_available(), device_name())"` 查询。
- 保存断点/权重时参数自动拿回 CPU，`.npz` 跨设备通用。
- **诚实说明**：作者机器无显卡，GPU 路径尚未在真卡上实测，仅用模拟测试覆盖转换点；有卡的贡献者请帮忙实测抓 bug。

---

## 一、多任务网络

### 结构

「一个网络处理多任务」在工程上叫**多任务学习（Multi-Task Learning）**，这里用经典的 **共享主干 + 任务头（shared-bottom）**：

```
输入 x(4维)  +  任务编号 one-hot(3维)
                    │
              ┌─────▼─────┐
              │ Linear 7→64 │
              │   ReLU      │
              │ Linear 64→64│   ← 共享主干：学通用特征
              │   ReLU      │
              └─────┬─────┘
         ┌──────────┼──────────┐
         ▼          ▼          ▼
   Head0: 64→32→1  Head1: 64→32→1  Head2: 64→32→3
      MSE 回归     BCE 二分类     Softmax 三分类
```

- 任务编号以 one-hot 拼进输入，主干知道「现在在服务谁」；
- 三个任务头各自独立，但**梯度回传到同一套主干参数**；
- 主干被迫学到对三种任务都有用的通用表示。

### 实测结果

默认参数（`--epochs 60 --seed 42`，每任务 960 训练 / 240 测试样本）：

| 任务 | 损失 | 指标 |
| --- | --- | --- |
| 回归 | 0.0144 | RMSE **0.1201** |
| 二分类 | 0.2121 | accuracy **95.83%** |
| 三分类 | 0.1247 | accuracy **94.17%** |

训练收敛过程（验证 score = 三个任务损失按权重求和）：

| epoch | 1 | 10 | 20 | 40 | 60 |
| --- | --- | --- | --- | --- | --- |
| score | 3.6256 | 0.8029 | 0.4760 | 0.3868 | 0.3542 |

模型规模 **11,077 个参数**。数据全部代码生成（`sinai_nn/data.py`），不需要下载：

| 任务 | 输入 | 标签规则 |
| --- | --- | --- |
| 回归 | `x ~ U(-2,2)^4` | `sin(x₀)+0.5·cos(1.5x₁)+0.1x₂+噪声` |
| 二分类 | `x ~ N(0,1)^4` | `x₀x₁+0.8x₂-0.3x₃ > 0`，2% 标签噪声 |
| 三分类 | `x ~ N(0,1)^4` | `atan2(x₁,x₀)+0.4x₂` 的角度扇区 |

---

## 二、对话模型

### 应答流程

聊天不是单靠一个生成模型硬扛，而是**检索 + 生成混合**，每条回复都标注来源：

```
用户提问
   │
   ├─ ① 知识库检索（字符 bigram Jaccard 相似度）
   │     命中 → [知识库] 返回有依据的答案
   │
   ├─ ② 字符级 Transformer 自回归生成
   │     生成 ≥2 字 → [生成] 输出接话
   │
   └─ ③ 都不行 → 从语料里找最相似句的下一句
          → [语料] 输出，如实标注
```

有知识命中时直接返回知识库答案，不再叠加生成；只有没有依据时才让生成模型接话，生成不合格就退回语料检索。这样既做到了「能回答具体问题」，又保留了「能顺着上下文接话」。

### 命令行对话窗口

`python chat_window.py` 打开交互窗口，比 `chat.py talk` 多了三样东西：

- **多轮上下文**：默认保留 20 轮，超出部分压成摘要（`--context-turns` 可调，`--no-context` 可关）。模型 `max_seq=96`，所以实际送进 prompt 的是「摘要 + 最近几轮」；
- **历史记录**：`/history` 看带时间戳的完整对话和摘要，`/clear` 清空；对话自动存到 `data/chat_history.json`，下次启动恢复，`--no-history` 可不留痕；
- **斜杠命令**：`/compact` 压缩旧对话、`/context` 看实际上下文、`/save` `/load` 手动存读、`/help` 帮助、`/config` 当前配置与参数量、`/presets` 列出所有规模预设（含 72B）、`/reset` 重载模型、`/seed N` 改随机种子、`/quit` 退出。异常会写进 `data/chat.log`。

窗口启动时显示模型、参数量和各类回复来源的颜色标注。`python chat.py window` 是同一个窗口的快捷入口；Windows 下也可双击 `start_chat.bat`。

### 手写的东西

- `Embedding`：id → 向量，反向用 `np.add.at` 把梯度累加回对应行；
- `LayerNorm`：gamma/beta 可学习，反向按均值/方差的导数公式手算；
- **多头因果注意力**：手写 Q/K/V 投影、缩放点积、上三角掩码、多头拆分合并，反向依次求 `dV = Pᵀ·dO`、`dP = dO·Vᵀ`、`dS = P⊙(dP − Σ(dP⊙P))`、`dQ/dK`；
- Pre-LN TransformerBlock：残差连接的梯度是两条支路相加；
- 自回归生成：每步取最后 `max_seq` 个 token，取最后位置的 logits 除以温度后采样，遇到 EOS 停止。

词表 **2,462**，配置 `dim=64 / heads=4 / layers=2 / ff=128`，参数量 **390,302**。CrossWOZ 语料训练 1200 步：**平滑 loss 8.94 → 2.02**（困惑度 7.6）。日志同时打印单步 loss、平滑 loss 和学习率；末段用余弦衰减收敛，并自动恢复平滑 loss 最低的权重，避免单 batch 抖动（例如第 1200 步单步 loss 回到 2.36）影响最终模型。

### 实测对话

```
你: 你好
小AI[语料]: 你好呀有什么可以帮你的吗

你: 你是谁
小AI[知识库]: 我是 SinAI，一个从零手写的神经网络项目，只用 NumPy，不用任何深度学习框架。

你: 推荐一个门票免费的景点
小AI[知识库]: 推荐您去中国国家博物馆。

你: 附近的餐厅有推荐的吗
小AI[知识库]: 为您推荐为蓝俱乐部西餐厅。

你: 什么是反向传播
小AI[知识库]: 反向传播用链式法则把损失对输出的梯度逐层传回前面的层，再用优化器更新参数。

你: 今天天气不错
小AI[语料]: 是啊适合出去走走
```

### 能力边界（说实话）

- CrossWOZ 是**任务型对话**（订酒店、查景点、打车），不是开放域闲聊。模型能学会「问景点→推荐景点」「问地址→给地址」这类真实接话，但聊抽象话题仍然吃力。
- 39 万参数的字符模型生成仍会从句子中间截出片段（比如「的。那没有啊？」），所以质量门槛很严：以虚词开头、重复拼贴、带模板痕迹的生成一律丢弃，改走检索兜底。实测大多数回复来自 `[知识库]` 或 `[语料]`，`[生成]` 很少出现——这是刻意的取舍，宁可少说也别胡说。
- `[知识库]` 的答案是检索出来的，不是模型"想"出来的——好处是不会胡编事实；内置项目知识优先于 CrossWOZ 条目。
- 这离 ChatGPT 那种助手差得远。要更远，需要开放域对话语料、更大的模型和算力；但这里的层、注意力、损失、优化器、训练循环都是可复用的地基。
- 纯英文输入不再交给生成模型：词表里虽有英文字母，但模型只学过中文任务型对话，`hello` 会被接成酒店/餐厅名碎片。现在常见英文寒暄直接回中文，其余英文输入给出能力提示；含中文的混合输入（如「Python 是什么」）仍走正常流程。

### 思维链 + Web 检索推理

小模型本身不会推理，所以这里用的是**显式流程**：理解问题 → 拆检索词 → 查离线知识库和网页 → 按相关度筛证据 → 从证据里抽答案。每一步都会打印出来，可以检查它是不是在瞎猜。

```bash
python chat.py reason "Python 是什么" --show-trace   # 带完整轨迹
python chat.py reason "用了什么框架" --no-web        # 只用离线知识库
```

对话窗口里：`/reason 问题` 临时推理一次并显示轨迹；`/web on` / `/web off` 切换自动推理（设置写入 `data/chat_settings.json`，下次启动仍生效；命令行 `--auto-reason` 可临时强制开启）；`/trace` 看上一轮轨迹。

**自言自语式思考链（默认）**：推理过程不再只列冷冰冰的步骤标签，而是渲染成第一人称的「自己和自己对话」——「嗯，这个问题是问定义……我去查了查……好，我把最贴切的拿出来」。窗口里用 `/cot off` 可切回步骤式（`/cot on` 切回），`/config` 会显示当前样式；命令行用 `python chat.py reason "问题" --monologue`；API 走 `sinai-reason` 模型或加 `think_aloud: true`，思考链会出现在 OpenAI 风格的 `message.reasoning_content` 字段里。

这条思考链借用了**蒸馏来的 DeepSeek 思路示范**：`distill_cot.py` 用 DeepSeek 思考模式（`thinking: enabled`）批量产出「问题 → reasoning_content → 答案」样本，存进 `data/distilled_cot.json`（已 gitignore）。问题相似时，`sinai_nn/chat/cot.py` 会挑最相关的一段作为「参考思路」插进独白里。注意两层边界：① 示范只影响**怎么说**，答案仍来自本地真实检索/内置常识/算式，不拿蒸馏答案冒充；② 蒸馏样本是中英混合的 DS 原始思考，英文更准，按原样展示不翻译。没有样本时也能靠模板把 trace 转成独白。思考 token 也计费，代价远高于只蒸答案的 `distill.py`。

### 算式直接计算

输入 `1+1`、`(2+3)*4`、`sqrt(9)+1` 这类算式会直接算出结果，标注 `[计算]`，不查知识库、不走 Web，也不交给小模型。支持 `+ - * / // % **`、括号、小数、`pi/e` 和 `sqrt/abs/round/min/max` 等常见函数；「算一下 3+5 等于多少」和全角符号也能识别。用 AST 白名单解析，不执行任意代码；除数为 0、指数或结果过大会给出明确提示。

### 读取用户给的 URL

对话窗口用 `/url https://example.com/article` 读取公开网页；在 `/reason` 或自动推理里贴 URL，也会把它作为高权重证据，轨迹会写「用户 URL 已读取」。

安全边界：**只允许 `http` / `https`**，拒绝 `file://`、`ftp://`、`javascript:` 等协议；拒绝 `127.0.0.1`、`10.x.x.x`、`192.168.x.x`、`172.16~31.x.x`、`169.254.x.x`、`::1` 等本机/内网/链路本地地址，域名会先解析再逐个 IP 检查（防「域名指向内网」）；不允许 URL 里带账号密码；重定向逐跳复检、最多 5 跳；响应最多 200 KB，8 秒超时。页面只抽标题和正文文本，不执行任何脚本。

> 注意：这是应用层的 SSRF 防护。校验通过后到实际连接之间仍有极小的 DNS 重绑定窗口；要彻底消除需要把连接固定到已校验 IP，当前纯标准库实现没做到这一步。

实现：

- `sinai_nn/chat/web.py`：纯标准库，urllib 抓公开 Bing 结果页，正则提取标题/摘要/链接；1 小时磁盘缓存、代理失败自动直连、异常静默降级。另有 `fetch_url()` 读取用户 URL，带协议/内网/重定向/大小限制，不引入新依赖。
- `sinai_nn/chat/reasoning.py`：问题分类、检索词改写、bigram 证据打分、答案句抽取；离线知识库答案优先且直接采用。
- `sinai_nn/chat/data.py` 里有极小的内置常识兜底表（如「人有几个耳朵」→「人有两个耳朵。」）。命中时推理轨迹会标注「内置常识」，不伪装成 Web 证据；没收录的常识问法仍可能答不出。

**关于 Web 检索的抓取方式**：没有 API key，做法是请求一次公开 Bing 搜索页并解析 HTML。它不是通常意义的爬虫——**不翻页、不递归跟进链接、不批量扫站**；只在用户主动问事实类问题、离线知识库没接住时触发一次，结果缓存 1 小时进一步减少请求；只取搜索引擎公开展示的内容，不涉及登录或权限绕过；User-Agent 明确标注 `SinAI-Research/0.2`，不伪装浏览器。

已知局限：

- **依赖页面结构**：Bing 改版或反爬会让正则解析失败，此时静默返回空并降级到离线知识库，不会崩，但答案质量会退回领域条目。
- **没有语义理解**：只是把问题（或简单改写的检索词）丢给 Bing，再用 bigram 重叠度挑句子。「量子计算是什么」可能搜到讲「量子」的文章——字面像，但不精确。
- **来源未必可靠**：只保证附上链接，不保证网页内容正确或不过时，请自行核对。
- **缓存 1 小时**：期间网页更新不会反映；想立刻刷新就删 `data/web_cache/` 下对应文件。

想去掉「爬 HTML」可改用官方搜索 API（Bing Web Search / Brave Search 等），但需要 API key，会破坏「只装 numpy、零配置就能跑」的初衷。这个取舍目前选了后者。

**边界**：这是流程上的推理，不是模型真的「想明白了」。答案质量取决于检索结果；每条 Web 答案都附来源链接，请自行核对。多跳问题（需要跨多条证据推导）目前拆不动。缓存写在 `data/web_cache/`（已加入 `.gitignore`）。

### HTTP API：对外提供服务

`api_server.py` 把对话能力包成 HTTP 服务，别的程序（网页、脚本、别的语言）都能调用。只依赖标准库 + NumPy，模型启动时加载一次，不会每个请求重读权重。

```bash
python api_server.py                          # 默认 127.0.0.1:8000，无鉴权
python api_server.py --port 9000 --no-web     # 换端口；推理默认不联网
# 对外网开放：必须显式指定 host，强烈建议加 token
python api_server.py --host 0.0.0.0 --port 8000 --token 我的密钥 \
  --cors-origin 'https://example.com'
```

token 也可放环境变量 `SINAI_API_TOKEN`，命令行请求带 `Authorization: Bearer 我的密钥`。默认监听 `127.0.0.1`、不设 CORS；监听非本机地址且没 token 时会在启动时告警。

端点：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 模型名、设备、词表大小、知识库条数 |
| GET | `/` | 接口说明 |
| POST | `/api/ask` | 混合应答：算式直算 → 知识库 → 生成接话 |
| POST | `/api/reason` | 思维链推理，返回答案与逐步轨迹 |
| GET | `/v1/models` | OpenAI 兼容：模型列表 |
| POST | `/v1/chat/completions` | OpenAI 兼容：chat 请求（支持 `stream`） |

请求与响应示例（Windows PowerShell 用 `Invoke-RestMethod`，或任意语言的 HTTP 客户端）：

```bash
curl -s http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"北京是中国的首都吗"}'
# {"question":"北京是中国的首都吗","parts":[{"source":"知识库","text":"北京是中国的首都。"}],"answer":"[知识库] 北京是中国的首都。"}

curl -s http://127.0.0.1:8000/api/reason \
  -H 'Content-Type: application/json' \
  -d '{"question":"水的化学式是什么","use_web":false}'
# {"question":"...","answer":"水的化学式是 H2O，由两个氢原子和一个氧原子组成。","trace":[{"step":"理解","detail":"..."},...]}
```

`/api/ask` 可选 `temperature`（0.1~2.0）、`max_new`（1~200）、`seed`；`/api/reason` 可选 `use_web`（默认 `true`，设 `false` 只用离线知识库）。推理会做 Web 检索，比问答慢。

**OpenAI 兼容**：同一服务还暴露了 `GET /v1/models` 和 `POST /v1/chat/completions`，标准 OpenAI 客户端改个 `base_url` 就能接：

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")  # 配了 --token 就填那个
resp = client.chat.completions.create(
    model="sinai-chat",
    messages=[{"role": "user", "content": "北京是中国的首都吗"}],
)
print(resp.choices[0].message.content)
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sinai-chat","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

协议细节：
- `model` 支持 `sinai-chat`（推理链）和 `sinai-reason`（深度引擎，可带 `use_web` 字段）；`sinai-chat` 走推理链，`sinai-reason` 走深度引擎并在 `reasoning_content` 返回思考链。
- `messages` 取**最后一条 user 内容**当问题；assistant 历史不参与（模型没有多轮状态）。**system 内容现在会作为提示词注入**（见下）。
- 支持 `temperature`、`max_tokens`（超过 200 自动收敛到 200）、`seed`、`stream`（SSE，帧格式 `chat.completion.chunk`，末尾 `data: [DONE]`）、`think_aloud`（布尔）。
- `usage` 的 token 数按**字符数**计——本项目是字符级模型，token 就是单个字符，与 OpenAI 的 BPE token 不是一回事，别拿它对账计费。
- 流式是**整段答案生成完后按字符分块下发**，不是逐 token 实时生成；首字延迟就是完整生成耗时。
- `functions` / `tools` / `response_format` 等高级字段不处理（静默忽略），不要把本项目当真大模型用。

**提示词注入**：`system` 消息（或自定义端点的 `instruction` 字段）现在真的生效，分两类：
- **背景知识**：有实质内容的 system 文本会作为「用户提供的背景」高权重证据参与作答，优先于 bigram 检索。例如 `{"role":"system","content":"SinAI 是用 NumPy 从零写的"}` 再问「它是什么写的」就会命中这段背景。纯角色套话（「你是一个助手」）只当角色，不当知识。
- **行为开关**：system 里写「一步一步思考 / 自言自语 / chain of thought」会自动切到推理并给出思考链；「简洁 / 简短」缩短回答，「详细 / 展开」加长。也可显式加 `think_aloud: true`，思考链出现在 OpenAI 风格的 `message.reasoning_content` 字段（DeepSeek reasoner 同款位置），最终答案仍在 `content`。

```python
resp = client.chat.completions.create(
    model="sinai-chat",
    messages=[{"role": "system", "content": "SinAI 用 NumPy 从零手写。请一步一步思考"},
              {"role": "user", "content": "它是什么写的"}],
)
print(resp.choices[0].message.reasoning_content)  # 自言自语思考链
print(resp.choices[0].message.content)            # 注入背景给出的答案
```

自定义端点同样支持：`POST /api/ask` 和 `/api/reason` 加 `{"instruction": "..."}` 即可。

错误统一返回 `{"error":{"code":"...","message":"..."}}`，含 400 参数错、401 鉴权失败、403 无管理权限、404 未知路径、413 请求体过大、429 创建过频、500 服务内部错。安全边界：请求体 ≤64KB、问题 ≤2000 字、推理串行化避免共享随机状态竞争；**它只是应用层的 HTTP 服务，没有做 HTTPS 或请求隔离，真要公网长期部署请放在 Nginx/网关后面**。实现见 `api_server.py`，端到端测试 `tests/test_api.py`（含提示词注入，注入假 engine 不加载真实模型）。

### 开放平台控制台（登录 / 用量 / Key / 计费 / 文档）

启动服务后打开：

```
http://127.0.0.1:8765/console
```

是参考 platform.deepseek.com 深色风格的控制台：先**注册/登录**（用户名 + 密码，不用记长 token），进去后有六个视图——用量信息（真实 token 统计与按日柱状图、最近调用明细）、API keys、充值（静态演示）、账单（静态演示）、接口文档。第一个注册的用户自动成为管理员。会话 token 用 `sess-` 前缀、存在浏览器 sessionStorage，重启服务仍有效。

**账号**：密码用 PBKDF2-HMAC-SHA256 加盐哈希存 `data/api_users.json`（gitignore），明文不落盘。长 Key 只给程序调用，人只记账号密码。

端点：

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| POST | `/api/register` | 无需 | `{"username":"...","password":"..."}` → 会话 token + 用户信息 |
| POST | `/api/login` | 无需 | 同上 → 会话 token；错密码 401 |
| POST | `/api/logout` | 会话 | 注销会话 |
| GET | `/api/me` | 会话/主 token | 当前登录态 |
| POST | `/api/newkey` | 会话/主 token | `{"name":"我的应用","note":"可选"}` → `key`（只此一次）、`masked`、`created` |
| GET | `/api/keys` | 会话/主 token | 脱敏列表：管理员看全部，普通用户只看自己 |
| POST | `/api/revoke` | 会话/主 token | `{"name":"..."}` 撤销本人 Key |
| GET | `/api/usage` | 会话/主 token | 今日/累计 token、按模型/按日、最近明细 |
| GET | `/console` | 无需 | 控制台网页 |

**鉴权规则**：`/api/ask`、`/api/reason`、`/v1/chat/completions` 接受主 token、登录会话或任意有效用户 Key；建/列/撤 Key 与看用量只认登录会话或主 token——**纯 API Key 不能管理账号**。Key 以 `sk-sinai-` 开头，只把 SHA-256 哈希写入 `data/api_keys.json`（gitignore），明文仅在创建响应里出现一次。

**用量**：每次问答按归属账号记录 prompt/completion token（字符级模型，1 token = 1 字符）到 `data/api_usage.json`（gitignore）；最多保留 5000 条。充值和账单页是纯静态演示，无商户通道、不产生真实交易。

防护：Key 名称 1~40 字、总量 ≤100、同一 IP 每分钟最多创建 5 个（超出 429）；账号名 3~20 位、密码 ≥6 位。这些是应用层轻量限制，**挡不住蓄意攻击**；公网部署务必加网关鉴权/HTTPS。测试见 `tests/test_keys.py`、`tests/test_platform.py`（临时目录 + 假 engine，不加载真实模型）。另附 `web/newkey.php`：放到 PHP 站并把 `$SINAI_API` 指向本服务即可自助领 Key。

### 后台文档系统（PHP 驱动，管理员在线增改）

接口文档不是写死在网页里的，而是由一个独立的 **PHP 文档服务**管理，管理员可以在控制台「接口文档」页直接新增、编辑、删除文档，改动即时生效，无需改代码或重启。

一键启动两个服务（Windows）：

```
start_platform.bat
```

它会启动 API 服务（8765）、先用 `php docs-php/seed.php` 导入 22 篇内置文档种子（已有内容会跳过，不覆盖你的在线修改），再启动 PHP 文档服务（8001）。也可手动：

```bash
# 终端 1：主 API
python api_server.py --model checkpoints/chat_balanced.npz --port 8765 --token 你的密钥
# 终端 2：PHP 文档服务（需 PHP 8.x）
php docs-php/seed.php                       # 首次导入种子
php -S 127.0.0.1:8001 -t docs-php
```

打开 `http://127.0.0.1:8765/console` → 用管理员账号登录 → 点左侧「接口文档」。管理员会看到「＋ 新增文档」按钮和每篇文档右上角的「编辑 / 删除」；普通用户只读。文档用 Markdown 编写，服务端用 `marked` 渲染、`DOMPurify` 净化。

**存储**（都在 `docs-php/data/`，已 gitignore）：每篇是一个 `pages/<id>.md`（顶部 frontmatter 写 title / group / tags），索引在 `index.json`，每次保存前自动把旧版存入 `history/`（最多保留 20 版）。方案参考了文件型 Wiki（md + 索引 + 历史版本），全程 PHP 标准库实现，无框架、无数据库。

**鉴权**：文档服务读主服务的 `data/api_users.json` 校验会话 token 与 `is_admin`，复用同一套登录，不用二次登录。读接口公开，写接口（save / delete）仅管理员可用；CORS 只允许本机 8765 / 8001 来源。文档服务地址默认 `http://<当前主机>:8001/api.php`，部署到别处可在页面里设 `window.SINAI_DOC_API` 覆盖。

PHP 文档 API：

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| GET | `api.php?action=list` | 公开 | 文档列表（按分组/顺序） |
| GET | `api.php?action=get&page=id` | 公开 | 读取一篇 Markdown（可 `&version=` 读历史） |
| GET | `api.php?action=history&page=id` | 公开 | 历史版本列表 |
| GET | `api.php?action=search&q=...` | 公开 | 全文搜索 |
| GET | `api.php?action=me` | 会话 | 当前身份与是否管理员 |
| POST | `api.php?action=save` | 管理员 | `{"page","title","group","tags","content"}` 保存/新增 |
| POST | `api.php?action=delete` | 管理员 | `{"page"}` 删除（含历史版本） |

> 文档服务只监听 `127.0.0.1:8001`，公网部署请放在网关后面并加 HTTPS；写接口虽有管理员校验，但没有做速率限制。种子内容与导入逻辑在 `docs-php/seed.php`，改内置默认文档改这里。

> 前端文档站首页是 `docs-php/index.php`（分组导航、搜索、主题切换、管理员在线增删改历史），直接打开 `http://127.0.0.1:8001/` 即可。

---

## 三、语料来源：CrossWOZ

对话语料不再只有内置的 52 句。使用指定的清华对话数据集 [thu-coai/CrossWOZ](https://github.com/thu-coai/CrossWOZ)：

```bash
# 数据来源：https://github.com/thu-coai/CrossWOZ
# Windows 下 curl 需要 --ssl-no-revoke，其他系统可去掉
curl -L --ssl-no-revoke \
  "https://raw.githubusercontent.com/thu-coai/CrossWOZ/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz/train.json.zip" \
  -o data/crosswoz/train.json.zip
python prepare_crosswoz.py
```

CrossWOZ 是 TACL 2020 论文发布的**中文跨域任务型对话数据集**：5,012 段训练对话、84,692 轮发言，覆盖酒店、餐厅、景点、地铁、出租车五个领域。每条消息都有 `role`（usr / sys）和 `content`，是真正的「用户说一句、系统回一句」。

`prepare_crosswoz.py` 做的转换：

- 直接读 `train.json.zip`，抽取所有相邻的「用户话 → 系统话」；
- 清理换行和多余空白，截断超长句子；
- 按「问句 → 答句」交替写成 `data/crosswoz/crosswoz_corpus.txt`；
- 短问题、有实质内容的回答另存 `data/crosswoz/crosswoz_knowledge.json`，作为检索知识库补充。

实际转换结果：

| 项目 | 数量 |
| --- | --- |
| 对话 | 5,012 段（官方训练集） |
| 真实问答对 | 38,767 |
| 语料行数 | 77,534（问句/答句交替） |
| 知识库条目 | 37,012 |
| 字符表 | 2,450（模型词表 2,453，含 PAD/BOS/EOS） |

内置对话在 `CORPUS` 里重复 12 次，保住项目自身的接话风格；`sinai_nn/chat/data.py` 在外部文件缺失时会自动退回纯内置语料，项目仍可运行。

顺带说明：DeepSeek 官方 GitHub 仓库只开源了模型代码、权重和评测脚本，README 写明用了 14.8T tokens 预训练，但**没有公开训练语料**，所以最终采用了你指定的 CrossWOZ。

---

## 目录结构

```
SinAI/
├── run.py                       # 多任务网络 CLI：train / eval / demo
├── chat.py                      # 对话 CLI：train / talk / ask / window
├── chat_window.py               # 命令行对话窗口（多轮上下文 + 命令）
├── api_server.py                # HTTP API + OpenAI 兼容端点
├── distill.py                   # 蒸馏答案：扩知识库（关思考，便宜）
├── distill_cot.py               # 蒸馏思考链：DeepSeek reasoning_content
├── plot_training.py             # 从断点画 Loss/PPL 曲线
├── prepare_crosswoz.py          # CrossWOZ 原始数据 → 对话语料/知识库
├── README.md
├── CONTRIBUTING.md              # 贡献指南：分支分工、测试与 PR 规范
├── MODEL_CARD.md                # 模型卡：能力边界与局限
├── CHANGELOG.md                 # 更新记录
├── start_chat.bat               # Windows 一键启动对话窗口
├── start_platform.bat           # Windows 一键启动开放平台（API 8765 + 文档 PHP 8001）
├── .github/workflows/
│   ├── tests.yml                # 每次 push/PR 自动跑测试
│   ├── train-manual.yml         # 手动触发：短时段训练并上传模型
│   ├── train-smoke.yml          # 每周定时：tiny 试跑 + 全量测试
│   └── train-relay.yml          # 手动分段接力长训（断点 artifact）
├── requirements.txt
├── data/crosswoz/
│   ├── train.json.zip           # 官方训练集（13.6 MB，5,012 段对话）
│   ├── crosswoz_corpus.txt      # 转换后的 77,534 行语料
│   ├── crosswoz_knowledge.json  # 转换后的 37,012 条知识
│   └── train.log                # 本轮训练日志
├── checkpoints/
│   ├── best.npz                 # 多任务网络权重
│   └── chat.npz                 # 对话模型权重
├── sinai_nn/
│   ├── core.py                  # Module / Linear / ReLU / Tanh / Sigmoid / Sequential
│   ├── losses.py                # MSE / BCEWithLogits / CrossEntropy
│   ├── optim.py                 # SGD(动量) / Adam
│   ├── model.py                 # MultiTaskNet：共享主干 + 任务头
│   ├── data.py                  # 合成数据 + DataLoader
│   ├── trainer.py               # 多任务训练循环 + 梯度累积 + 指标
│   ├── utils.py                 # 随机种子 / 权重保存加载
│   ├── paths.py                 # 项目根路径解析（任意工作目录可用）
│   ├── backend.py               # 可选 CuPy 后端代理（默认 NumPy）
│   └── chat/
│       ├── config.py            # ChatConfig / 预设规模 / 参数量计算 / 内存预检
│       ├── sharding.py          # np.memmap 磁盘分片存储
│       ├── layers.py            # Embedding / LayerNorm / 多头注意力 / TransformerBlock
│       ├── model.py             # CharTransformer（支持 float32）
│       ├── data.py              # 语料 / 分词器 / 知识库 / 检索器
│       ├── train.py             # 训练、自回归生成、断点续训、权重持久化
│       ├── web.py               # 轻量 Web 检索（纯标准库 + 缓存）
│       ├── reasoning.py         # 思维链：问题分类 / 证据打分 / 答案抽取
│       ├── cot.py               # 自言自语思考链：蒸馏样本示范 + 轨迹渲染
│       ├── prompt.py            # 提示词注入：system/instruction 解析与证据注入
│       ├── keys.py              # API Key 存储：哈希落盘 / 创建 / 校验 / 撤销 / 归属
│       ├── users.py             # 开放平台账号：注册登录 / PBKDF2 加盐 / 会话
│       └── usage.py             # Token 用量：按账号记录 / 统计汇总 / 明细
├── web/
│   ├── console.html             # 开放平台控制台（登录/用量/Key/计费/文档，/console 提供）
│   ├── newkey.php               # 单文件 PHP：表单自助创建 Key
│   └── vendor/                  # marked + DOMPurify：文档 Markdown 渲染（同源 serve）
├── docs-php/                    # PHP 文档后台（参考文件型 Wiki，无框架）
│   ├── api.php                  # 文档 CRUD API：list/get/history/search/save/delete + 管理员鉴权
│   ├── seed.php                 # 22 篇内置文档种子（首次启动导入，--force 覆盖）
│   ├── data/                    # 运行时数据（gitignore）：pages/*.md + index.json + history/
│   └── vendor/                  # PHP 服务自带的 marked / DOMPurify 副本
├── docs/
│   └── index.php                # 单文件文档系统（外部 JSON 配置）
└── tests/
    ├── test_sinai_nn.py         # 多任务网络测试
    ├── test_chat.py             # Transformer 梯度校验与对话冒烟测试
    ├── test_scale.py            # 规模配置、分片、窗口逻辑测试
    ├── test_crosswoz.py         # CrossWOZ 语料转换与接入测试
    ├── test_paths.py            # 任意工作目录启动
    ├── test_reasoning.py        # 推理链（假搜索器，不依赖外网）
    ├── test_prompt.py           # 提示词注入与自言自语思考链
    ├── test_api.py              # HTTP API 与 OpenAI 兼容端点（假 engine）
    ├── test_keys.py             # API Key 存储与创建/列表/撤销端点
    ├── test_platform.py         # 账号系统与 Token 用量统计端点
    ├── test_distill.py          # 蒸馏脚本（离线假 API）
    ├── test_resume.py           # 断点续训与优雅停止
    └── test_backend.py          # CuPy 后端路由（假 GPU 模拟）
```

---

## 文档系统（单文件 PHP + 外部 JSON）

`docs/index.php` 是自带后台的中文文档站：Markdown 渲染、代码高亮、目录树、标签、全文搜索、修订历史、密码登录。启动：

```bash
cd docs && php -S 127.0.0.1:8080
# 浏览器打开 http://127.0.0.1:8080/
```

**所有内容都在外部 JSON 里，不需要改 PHP**：

| 文件 | 作用 |
| --- | --- |
| `docs/data/config.json` | 站名、版本、标语、每页条数、最大修订数、默认标签、初始管理员账号密码 |
| `docs/data/default_docs.json` | 首次启动写入的默认章节（`nodes` 数组） |
| `docs/data/docs.json` | 运行时章节数据，后台编辑时写入 |
| `docs/data/tags.json` | 运行时标签库 |
| `docs/data/revisions.json` | 修订历史 |
| `docs/data/admin.json` | 管理员账号，密码为 hash |

改 `config.json` 后删掉 `data/` 下的 `docs.json` / `tags.json` / `admin.json`，下次访问即按新配置重建。两个外部 JSON 缺失或非法时系统退回内置默认值，不会白屏。运行时文件已加入 `.gitignore`；含初始密码的 `config.json` 入库，部署时请确保 Web 服务器禁止直接访问 `data/` 目录，登录后立即改密码。

---

## 手写部分到底写了什么

**前向传播**：`Linear` 用 He 初始化，计算 `x @ W + b`；激活函数逐层作用。反向时按链式法则算 `dW = xᵀ·dout`、`db = Σdout`、`dx = dout·Wᵀ`，任意前导维度都兼容。

**多任务梯度累积**（`trainer.py`）：

```python
self.model.zero_grad()
for task_id in range(3):
    logits = model.forward(xb, task_id)
    loss = losses[task_id].forward(logits, yb)
    dlogits = losses[task_id].backward()
    model.backward(dlogits, task_id)   # 梯度 += 累加到共享主干
for _, _, grad in model.parameters():
    grad /= n_batches
optimizer.step()                        # 三个任务只更新一次参数
```

**数值稳定**：BCE 直接吃 logits（`max(z,0) − zy + log(1+e^{−|z|})`）；softmax 先减行最大值；注意力掩码位置直接置 `-1e9`。

**优化器**：动量 SGD 与 Adam（一阶/二阶矩 + 偏差修正）都自己维护状态数组。

**验证**：每轮评估后保存得分最好的权重，训练结束自动恢复。

---

## 怎么扩展

**加第四个任务**（多任务网络）：
1. `data.py` 生成输入维度仍为 4 的新数据，加进 `make_datasets`；
2. `model.py` 把 `head_outputs` 改成如 `(1,1,3,2)`；
3. `losses.py` / `run.py` 给新任务加对应损失；
4. `trainer.py` 的 `evaluate` 加指标分支；`TASK_NAMES` 补名字。

主干、反向传播、优化器、保存加载都不用改。

**让对话更像样**（对话模型）：
- 把 CrossWOZ 的 `val.json.zip` / `test.json.zip` 也转成语料，或换入其他开放域中文对话数据，重跑 `python prepare_crosswoz.py` 和 `python chat.py train`；
- 往 `sinai_nn/chat/data.py` 的 `BASE_CORPUS` / `BASE_KNOWLEDGE` 里补日常对话和项目知识；
- 调大 `chat.py train` 的 `--steps / --dim / --layers`；
- 想换词级分词，改 `CharTokenizer` 为词表分词即可，模型结构不用动。

### 用 GitHub Actions 训练（分多次、短时段）

公开仓库的 Actions 分钟数免费，但单个 job 最多 6 小时，而且长时间占用容易被滥用检测盯上。这里按**每段最多 50 分钟、手动触发**设计，三个 workflow 在 `.github/workflows/`：

| 工作流 | 触发 | 做什么 |
| --- | --- | --- |
| `train-manual.yml` | 手动 | 选预设和目标步数，跑一段（默认 150 步），产出模型 + 日志 artifact；可选上传断点 |
| `train-smoke.yml` | 每周一 03:17 UTC + 手动 | 全量测试 + tiny 规模 80 步试跑，纯回归，不产出大模型 |
| `train-relay.yml` | 手动 | 分段接力：下载上一段的断点 artifact，读已完成步数，接着跑下一段，再上传新断点 |

接力用法：首段 `resume_run_id` 留空 → 记下这次的 Run ID → 下一段填进去，预设保持一致 → 重复到 `target_steps`。断点 artifact 含优化器状态和 RNG，保留 1 天，要接力别隔太久。段末用 `chat.py train --checkpoint-out` 写完整断点，参数与优化器状态一致。

**重要限制**：CI 检出不包含 CrossWOZ 语料和社区词表（都不入库），只有内置语料，词表约 235 字符。所以 Actions 训出来的模型和本地 800 步模型**词表口径不同，不能混用 checkpoint**；它适合做实验、验证脚本、跑小规模，想要能聊天的模型仍要本地拉语料重训。

---

## 常见问题

- **`pip install numpy` 很慢/超时**：换镜像源，例如 `pip install numpy -i https://pypi.tuna.tsinghua.edu.cn/simple`。
- **结果和 README 不完全一致**：检查 `--seed` 是否都是 42，以及 NumPy 版本；改种子会得到不同初始化和数据划分。
- **想让某个任务更重要**：`--weights 2 1 1` 调大它的损失权重，梯度按比例累加。
- **对话为什么有时只回几个字**：字符级小模型加任务型语料，生成仍然脆弱；已加检索兜底。继续加真实聊天语料、加大模型才是靠谱解法。
- **怎么确认反向传播没写错**：`python -m unittest discover -s tests -v`，里面用有限差分逐个校验了 Linear、注意力、LayerNorm、TransformerBlock 的解析梯度。


# 鸣谢

[DeepSeek-ai](https://github.com/deepseek-ai)提供API服务、部分代码参考自[DeepInfer](https://github.com/deepseek-ai/deepinfer)