# SinAI CE 社区版（0.2.0-ce）

**社区维护词表的版本。** 核心代码与主线一致，但不内置固定词表：`community/vocab.json` 是否存在、里面有哪些字符，由社区决定。切到主线（`main`，`0.1.0`）可查看带 CrossWOZ 语料和训练权重的标准版。

两个手写模型（默认纯 NumPy，可选 CuPy GPU 加速）：

1. 多任务网络：共享主干 + 回归/二分类/三分类任务头；
2. 对话模型：字符级 Transformer + 大因果注意力 + 检索增强问答。

不依赖 PyTorch / TensorFlow / JAX / autograd；反向传播、注意力、损失、优化器都是手写的。

---

## CE 版与主线有什么不同

| 项目 | main（0.1.0） | ce-community（0.2.0-ce） |
| --- | --- | --- |
| 词表 | 随训练语料自动构建 | 自动构建 **+ 追加 `community/vocab.json`** |
| 词表维护 | 维护者决定 | 社区 PR 决定，见 `CONTRIBUTING.md` |
| 语料 | 内置对话 + CrossWOZ | 同样支持，但仓库不绑定大文件 |
| 训练权重 | 提供 | 不提供，按社区词表自行训练 |

实现只有一处：`CharTokenizer.__init__` 会调用 `load_community_vocab()`，把社区字符并入词表。文件不存在时完全等价于主线，所以已有测试和脚本不需要改。

---

## 快速开始

```bash
pip install numpy

# 多任务网络
python run.py train && python run.py eval

# 对话模型（需要先准备语料，见主线 README 的 CrossWOZ 章节）
python prepare_crosswoz.py
python chat.py train --steps 1200
python chat_window.py
# Windows 也可双击 start_chat.bat（脚本里的 Python 路径按本机改一下）

# —— HTTP API（让别的程序调用小AI）——
python api_server.py               # 默认只监听 127.0.0.1:8000
curl http://127.0.0.1:8000/health

# —— 模型规模 ——
python -c "from sinai_nn.chat.config import list_presets; list_presets()"

# 全部测试：解析梯度 vs 数值梯度、训练、规模配置、窗口逻辑
python -m unittest discover -s tests -v
```

更多文档：[模型卡](MODEL_CARD.md)（能力边界与局限）、[更新记录](CHANGELOG.md)。

## 模型规模与断点续训

> 训练请从**项目根目录**运行 `python chat.py train`。`sinai_nn/chat/train.py` 是内部模块，虽然也支持直接 `python sinai_nn/chat/train.py` 跑一个简化训练，但没有规模预设等完整功能，容易因为它报相对导入错误——那通常意味着启动文件选错了。

`chat.py train` 支持规模预设，不用手敲一堆结构参数：

```bash
python chat.py train --preset tiny      # 39 万参数，秒级
python chat.py train --preset balanced  # 2778 万参数，作者机器实测甜点
python chat.py reason "问题"            # 推理功能与模型规模无关
```

`--preset` 只覆盖命令行里没显式指定的参数，所以可以微调：

```bash
python chat.py train --preset balanced --layers 6  # 用预设的其他值，但只跑 6 层
```

作者机器（8GB 内存 / 4 核）实测速度，batch=16、seq=48：

| 预设 | 参数量 | 训练内存 | 速度 | 500 步耗时 |
|---|---|---|---|---|
| tiny | 39 万 | <0.01 GB | 0.01s/步 | 秒级 |
| balanced | **2778 万** | 0.41 GB | 7.0s/步 | **约 58 分钟** |
| medium | 1.1 亿 | 1.65 GB | 15.8s/步 | 5+ 小时 |
| large / 70b / 72b | 53 亿+ | 79 GB+ | — | 作者机器跑不动 |

`balanced` 是当前 39 万参数的 71 倍。再往上不是装不进内存，而是**算力不够**：注意力是 O(n²·d)，层数叠上去代价非线性（8 层→10 层，速度从 7s 涨到 14.8s）。

## 可选 GPU 加速（CuPy）

默认始终是**纯 NumPy**。项目额外提供了一个**可选、显式开启**的 CuPy 后端：它只把数组运算从 `numpy` 换成一一对应的 `cupy`，反向传播代码一行不改，不引入任何深度学习框架。

```bash
pip install cupy-cuda12x          # 按你的 CUDA 版本选包，见 CuPy 官方安装表
python chat.py train --preset balanced --device gpu
python chat_window.py --device gpu
```

- **默认 CPU**：不装 CuPy、或不加 `--device gpu` 时，行为与纯 NumPy 完全一致。装了 CuPy 也不会自动切 GPU。
- **没装却强行开 GPU**：给出清晰报错并退出，不会崩。用 `python -c "from sinai_nn.backend import is_gpu_available, device_name; print(is_gpu_available(), device_name())"` 可查询。
- **权重兼容**：参数在 CPU 初始化后上传，保存断点/权重时自动拿回 CPU，`.npz` 与 CPU 完全通用，可跨设备续训。
- **诚实说明**：作者机器无显卡，**GPU 路径尚未在真卡上实测**，仅用模拟测试覆盖了转换点。有卡的贡献者请帮忙实测、抓 bug、分享加速比——这是当前最欢迎的贡献之一，见 `CONTRIBUTING.md`。

长训练支持断点续训——默认每 25 步存一次，中断后接着跑：

```bash
python chat.py train --preset balanced --steps 500 \
  --resume checkpoints/chat.resume.npz \
  --output checkpoints/chat_balanced.npz
```

**随时可以按 `Ctrl+C` 安全停止**：程序会捕获信号，把已完成的最新一步存成断点再退出（不会像强杀那样丢进度），下次用同一条命令加 `--resume` 就接着跑。终端里直接关窗口或强杀进程则来不及存盘，最多丢到上一个存档点。

断点文件含模型参数、Adam 一阶/二阶矩、RNG 状态和已完成步数，恢复后学习率按**新的总步数**重新计算余弦曲线。想换一个总步数继续跑也可以（比如先跑 200 步试水，再改成 500 步续训）。`--save-every` 可调存档间隔，设 0 关闭。

**最低点权重（默认）**：训练跑满设定步数后，程序会把**原始 loss 最低点**的权重恢复到模型并保存，而不是最后一步的权重——作者数据里 800 步训练的第 686 步 loss 1.996 是全程最低，最终交付的就是这一步的权重。最低点快照同时写进断点的 `bp{i}` 字段，断点体积约增加一个模型。

**早停（默认关闭）**：`--early-stop-patience N` 可让原始 loss 连续 N 步没创新低时提前停止，结束时同样恢复最低点权重。作者数据里 N=50 会在第 303 步误停（当时最低 2.6849 @ 253 步），因为 1.996 是突然出现的单点低值，在线规则无法预知；单步 loss 噪声大，一般不建议开启。

训练曲线可用 `plot_training.py` 从断点直接画出来（纯 NumPy，不需要 matplotlib）：

```bash
python plot_training.py --data checkpoints/chat.resume.npz --out data/training_curves.html
```

生成单文件 HTML：Loss / PPL 双轴、悬停看每步数值、可调平滑窗口、可导出 SVG。

用不同模型聊天：

```bash
python chat_window.py --model checkpoints/chat_balanced.npz
```

## 思维链 + Web 检索推理

小模型本身不会推理，所以这里用的是**显式流程**：理解问题 → 拆检索词 → 查离线知识库和网页 → 按相关度筛证据 → 从证据里抽答案。每一步都会打印出来，可以检查它是不是在瞎猜。

```bash
# 命令行问一句，带推理轨迹
python chat.py reason "Python 是什么" --show-trace

# 只用离线知识库，不联网
python chat.py reason "用了什么框架" --no-web
```

对话窗口里：

```
/reason Python 是什么   # 临时推理一次，显示思考过程
/web on                 # 打开自动推理：设置写入 data/chat_settings.json，重启仍生效
/web off                # 关掉自动推理（默认关），同样持久保存
/trace                  # 查看上一轮推理的思考过程
/cot on|off             # 切换自言自语 / 步骤式思考链
```

**自言自语式思考链（默认）**：推理过程不再只列冷冰冰的步骤标签，而是渲染成第一人称的「自己和自己对话」——「嗯，这个问题是问定义……我去查了查……好，我把最贴切的拿出来」。窗口里用 `/cot off` 可切回步骤式（`/cot on` 切回），`/config` 会显示当前样式；命令行用 `python chat.py reason "问题" --monologue`；API 走 `sinai-reason` 模型或加 `think_aloud: true`，思考链会出现在 OpenAI 风格的 `message.reasoning_content` 字段里。

这条思考链借用了**蒸馏来的 DeepSeek 思路示范**：`distill_cot.py` 用 DeepSeek 思考模式（`thinking: enabled`）批量产出「问题 → reasoning_content → 答案」样本，存进 `data/distilled_cot.json`（已 gitignore）。问题相似时，`sinai_nn/chat/cot.py` 会挑最相关的一段作为「参考思路」插进独白里。注意两层边界：① 示范只影响**怎么说**，答案仍来自本地真实检索/内置常识/算式，不拿蒸馏答案冒充；② 蒸馏样本是中英混合的 DS 原始思考，英文更准，按原样展示不翻译。没有样本时也能靠模板把 trace 转成独白。思考 token 也计费，代价远高于只蒸答案的 `distill.py`。

### 算式直接计算

命令行 `--auto-reason` 可临时强制开启，不写入设置文件。

### 读取用户给的 URL

对话窗口用 `/url https://example.com/article` 读取公开网页；在 `/reason` 或自动推理里贴 URL，也会把它作为高权重证据，轨迹会写「用户 URL 已读取」。

安全边界：**只允许 `http` / `https`**，拒绝 `file://`、`ftp://`、`javascript:` 等协议；拒绝 `127.0.0.1`、`10.x.x.x`、`192.168.x.x`、`172.16~31.x.x`、`169.254.x.x`、`::1` 等本机/内网/链路本地地址，域名会先解析再逐个 IP 检查（防「域名指向内网」）；不允许 URL 里带账号密码；重定向逐跳复检、最多 5 跳；响应最多 200 KB，8 秒超时。页面只抽标题和正文文本，不执行任何脚本。

> 注意：这是应用层的 SSRF 防护。校验通过后到实际连接之间仍有极小的 DNS 重绑定窗口；要彻底消除需要把连接固定到已校验 IP，当前纯标准库实现没做到这一步。

### 算式直接计算

输入 `1+1`、`(2+3)*4`、`sqrt(9)+1` 这类算式会直接算出结果，标注 `[计算]`，不查知识库、不走 Web，也不交给小模型。支持 `+ - * / // % **`、括号、小数、`pi/e` 和 `sqrt/abs/round/min/max` 等常见函数；「算一下 3+5 等于多少」和全角符号也能识别。用 AST 白名单解析，不执行任意代码；除数为 0、指数或结果过大会给出明确提示。

### 对话上下文与历史

窗口默认保留 20 轮，超出部分压成摘要而不是丢弃；但模型 `max_seq=96`，实际送进 prompt 的只有「摘要 + 最近几轮」。`--context-turns` 可调，`--no-context` 可关。

- `/compact` 手动压缩旧对话，`/context` 查看实际上下文，`/save` `/load` 手动存读；
- 对话自动存到 `data/chat_history.json`，下次启动恢复；`--no-history` 可不留痕；
- 异常写进 `data/chat.log`，窗口一关也能查；`/clear` 清空历史。

实现细节：

- `sinai_nn/chat/web.py`：纯标准库，urllib 直连 Bing 搜索页解析标题/摘要/链接；带 1 小时磁盘缓存、代理失败自动直连、任何异常静默降级。另有 `fetch_url()` 读取用户 URL，带协议/内网/重定向/大小限制。不引入新依赖。
- `sinai_nn/chat/reasoning.py`：问题分类、检索词同义扩展、bigram 证据打分 + 来源可信度排序、答案句抽取、算式直算；离线知识库答案优先且直接采用，避免被网页证据淹没。网页 URL 会解码后只显示域名 + 路径尾部。
- `sinai_nn/chat/data.py` 里有极小的内置常识兜底表（如「人有几个耳朵」→「人有两个耳朵。」）。命中时推理轨迹会标注「内置常识」，不伪装成 Web 证据；没收录的常识问法仍可能答不出。
- 网络不可用时完整降级到离线知识库，对话不会报错或卡住。

**关于 Web 检索的抓取方式**：这里没有 API key，做法是直接请求一次公开的 Bing 搜索结果页，用正则从 HTML 里提取标题、摘要、链接。它不是通常意义的爬虫——**不翻页、不递归跟进链接、不批量扫站**；只在用户主动问事实类问题、离线知识库没接住时才触发一次，结果缓存 1 小时进一步减少请求；只取搜索引擎公开展示的内容，不涉及登录或权限绕过；User-Agent 明确标注 `SinAI-Research/0.2`，不伪装浏览器。

已知局限：

- **依赖页面结构**：Bing 改版或反爬会让正则解析失败，此时静默返回空，自动降级到离线知识库，不会崩，但答案质量会退回 CrossWOZ 领域条目。
- **没有语义理解**：只是把问题（或简单改写的检索词）丢给 Bing，再用 bigram 重叠度挑句子。"量子计算是什么"可能搜到讲"量子"的文章——字面像，但不精确。
- **来源未必可靠**：只保证附上链接，不保证网页内容正确或不过时，请自行核对。
- **缓存 1 小时**：期间网页更新不会反映；想立刻刷新就删 `data/web_cache/` 下对应文件（该目录已加入 `.gitignore`）。

想去掉"爬 HTML"这件事，可改用官方搜索 API（Bing Web Search / Brave Search 等），但需要 API key，会破坏"只装 numpy、零配置就能跑"的初衷。这个取舍目前选了后者。

**边界**：这是流程上的推理，不是模型真的"想明白了"。答案质量取决于检索结果；每条 Web 答案都附来源链接，请自行核对。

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
- `model` 支持 `sinai-chat`（混合应答）和 `sinai-reason`（思维链推理，可带 `use_web` 字段）；名字里含 `reason` 就走推理。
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

### 前后端分离部署（AI 与 PHP 分处两台服务器）

把 Python AI 服务（如 `<AI服务器IP>`）与 PHP 网页服务分开部署时，采用「浏览器 HTTPS 访问 PHP 服务器 → Nginx 反代 AI（服务器间 HTTP）+ 共享账号文件」的架构。前端页面（`web/console.html`、`config.js`、`vendor/`）与 `docs-php/` 一起放到 PHP 服务器；通过 `web/config.js` 的 `apiBase`/`docApi` 或环境变量 `SINAI_USERS_FILE`、`SINAI_CORS_ORIGINS` 配置。AI 端启动加 `--shared-users --users-file 共享路径`，使一端登录另一端即时可见。

完整拓扑、Nginx 模板（含 SSE 关闭缓冲）、NFS 共享账号文件步骤与排错见 **[deploy/README.md](deploy/README.md)**。

---

## 在 VS Code 里跑不起来？

作者机器装了好几个 Python：VS Code 默认挑中的 3.15 和 WindowsApps 存根都**没有 NumPy**，会报 `ModuleNotFoundError: No module named 'numpy'` 或 `Python was not found; run without arguments to install from the Microsoft Store`。只有 WorkBuddy 自带的 3.13 装了 NumPy 2.5.5，对话窗口已在那个解释器下实测通过。

项目里已经放好 `.vscode/settings.json`，把解释器固定到验证过的 3.13。重新打开项目文件夹（或重载窗口）即可；前提是 VS Code 装了 Microsoft 的 Python 扩展，否则这些设置不生效。这个文件含作者本机路径，已加入 `.gitignore`，不会提交到 GitHub。重新打开后如果还是不对，命令面板执行 `Python: Select Interpreter`，手动选带 NumPy 的 3.13。

换机器或仍不生效时二选一：

1. VS Code 右下角选解释器 → 选装了 NumPy 的那个；在集成终端执行 `python -c "import numpy"` 确认能打印版本。
2. 给当前选中的解释器装依赖：`python -m pip install -r requirements.txt`。

另外三个常见坑：

- **建议打开项目根目录**，但已不再强制要求工作目录：模型、语料、知识库路径现在都由 `sinai_nn/paths.py` 相对项目根解析，从任意目录启动都能找到 `checkpoints/` 和 `data/`。
- **`chat_window.py` 是交互式窗口**，启动后停在 `你>` 等输入是正常的，不是卡死。输入 `/help` 看命令，`/quit` 退出。
- **`run.py` / `chat.py` 不带参数只打印帮助**。要写 `python run.py train`、`python chat.py talk` 或 `python chat_window.py`。

## 社区词表怎么用

```bash
cp community/vocab_template.json community/vocab.json
# 编辑 chars 数组，加入单个字符，例如 ["焱", "鑫", "の"]
python chat.py train --steps 1200
python -c "from sinai_nn.chat.data import CharTokenizer, CORPUS; print(CharTokenizer(CORPUS).vocab_size)"
```

`community/vocab.json` 会随仓库提交，方便看到社区贡献；本地试验时改完不提交即可。

字符表格式：

```json
{
  "version": "1",
  "source": "语料来源与许可",
  "contributors": ["your-github-id"],
  "chars": ["你", "好", "の"]
}
```
不合法项（词语、空白、控制字符）会被加载器过滤。新增字符会增大输出头（参数量约 `dim × 新增字符数`），进而需要重训模型。

## 项目结构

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
├── deploy/                      # 前后端分离部署：Nginx 模板 + 共享账号文件 + 完整指南
│   ├── README.md                # 分离部署步骤与排错
│   ├── nginx-sinai.conf         # Nginx 反代模板（含 SSE 关闭缓冲）
│   └── sync-users.sh            # 账号文件 rsync 同步脚本（NFS 不可用时的降级方案）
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
│   ├── config.js                # 前端部署配置：apiBase（AI 地址）/ docApi（文档 API 地址）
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

`docs/index.php` 是一个自带后台的中文文档站：Markdown 渲染、代码高亮、目录树、标签、全文搜索、修订历史、密码登录。启动方式：

```bash
cd docs && php -S 127.0.0.1:8080
# 浏览器打开 http://127.0.0.1:8080/
```

**所有内容都在外部 JSON 里，不需要改 PHP**：

| 文件 | 作用 |
| --- | --- |
| `docs/data/config.json` | 站名、版本、标语、每页条数、最大修订数、默认标签、初始管理员账号密码 |
| `docs/data/default_docs.json` | 首次启动写入的默认章节（`nodes` 数组，字段同运行时格式） |
| `docs/data/docs.json` | 运行时章节数据，后台编辑时写入 |
| `docs/data/tags.json` | 运行时标签库 |
| `docs/data/revisions.json` | 修订历史 |
| `docs/data/admin.json` | 管理员账号，密码为 hash |

改 `config.json` 后删掉 `data/` 下的 `docs.json` / `tags.json` / `admin.json`，下次访问即按新配置重建。两个外部 JSON 缺失或非法时，系统退回内置默认值，不会白屏。运行时文件已加入 `.gitignore`；含初始密码的 `config.json` 入库，部署时请确保 Web 服务器禁止直接访问 `data/` 目录（Apache 下首次启动会自动写 `.htaccess`），登录后立即改密码。

实测：改站名/标语/每页条数/标签/管理员账号密码 + 在 JSON 里新增章节后重建，首页、文档页、搜索页、标签页、登录页全部按新 JSON 渲染，无 PHP 警告。

---

## 贡献

详见 `CONTRIBUTING.md`。核心规则：只提交字符表和来源说明，不提交受版权保护的原始语料；PR 发到 `ce-community` 分支；涉及前向/反向传播改动必须附数值梯度校验。

### 用 GitHub Actions 训练（分多次、短时段）

公开仓库的 Actions 分钟数免费，但单个 job 最多 6 小时，长时间占用容易被滥用检测盯上。这里按**每段最多 50 分钟、手动触发**设计，三个工作流在 `.github/workflows/`：

| 工作流 | 触发 | 做什么 |
| --- | --- | --- |
| `train-manual.yml` | 手动 | 选预设和目标步数，跑一段（默认 150 步），产出模型 + 日志 artifact；可选上传断点 |
| `train-smoke.yml` | 每周一 03:17 UTC + 手动 | 全量测试 + tiny 规模 80 步试跑，纯回归，不产出大模型 |
| `train-relay.yml` | 手动 | 分段接力：下载上一段的断点 artifact，读已完成步数，接着跑下一段，再上传新断点 |

接力用法：首段 `resume_run_id` 留空 → 记下这次的 Run ID → 下一段填进去，预设保持一致 → 重复到 `target_steps`。断点 artifact 含优化器状态和 RNG，保留 1 天。段末用 `chat.py train --checkpoint-out` 写完整断点，参数与优化器状态一致。

**重要限制**：CI 检出不含 CrossWOZ 语料，也不含 `community/vocab.json`（都不入库），只有内置语料，词表约 235 字符。所以 Actions 训出来的模型和本地模型**词表口径不同，不能混用 checkpoint**；它适合做实验、验证脚本、跑小规模。CE 的词表贡献请照旧走 PR。

## 能力与边界

- 仍是**字符级**小模型，不是通用智能；语料决定它能聊什么。
- 对话应答是检索 + 生成混合：有知识命中直接给知识库答案；生成不合格就退回语料检索。大多数回复来自 `[知识库]` / `[语料]`，这是刻意的取舍。
- 纯英文输入不再交给生成模型：词表里虽有英文字母，但模型只学过中文任务型对话，`hello` 会被接成酒店/餐厅名碎片。现在常见英文寒暄直接回中文，其余英文输入给出能力提示；含中文的混合输入（如「Python 是什么」）仍走正常流程。
- 已知不足：知识库是轻量 bigram 检索，短句或泛化问法偶尔会误命中 CrossWOZ 的领域条目；生成小模型的回复仍不稳定，遇到不相关的输出直接换个说法即可。
- 推理走的是"检索证据 + 规则筛选"流程，不是模型内生的逻辑推理；复杂多跳问题（需要跨多条证据推导）目前拆不动。
- `balanced` 档 2778 万参数是作者机器实测能训练的上限附近；参数变多不等于变聪明——语料仍是那 7.8 万行 CrossWOZ，模型容量大了也学不出更多知识，只是拟合得更细。
- 72B 配置只是架构支持（精确参数量计算 + memmap 分片），作者这台 8GB 机器跑不动；详见主线 README 的规模章节。

---

## 目录

```
sinai_nn/            # 手写核心：层/损失/优化器/ Transformer / 训练循环
community/
  vocab_template.json # 社区词表模板
  vocab.json          # 社区词表（由 PR 维护，可本地覆盖）
docs/
  index.php           # 单文件文档系统
  data/
    config.json       # 外部配置（入库）
    default_docs.json # 外部默认章节（入库）
CONTRIBUTING.md       # 词表贡献指南
MODEL_CARD.md         # 模型卡：能力边界与局限
CHANGELOG.md          # 更新记录
start_chat.bat        # Windows 一键启动对话窗口
.github/workflows/
  tests.yml            # 每次 push/PR 自动跑测试
  train-manual.yml     # 手动触发：短时段训练并上传模型
  train-smoke.yml      # 每周定时：tiny 试跑 + 全量测试
  train-relay.yml      # 手动分段接力长训（断点 artifact）
chat.py / chat_window.py / run.py / prepare_crosswoz.py
tests/                # 梯度校验、语料接入、规模配置测试
```
