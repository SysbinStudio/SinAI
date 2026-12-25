<?php
declare(strict_types=1);

/**
 * 一次性种子脚本：把内置 API 文档写成 pages/*.md + index.json。
 * 仅当文档库为空时才导入，避免覆盖管理员在后台的修改。
 * 用法：php seed.php [--force]
 */

const ROOT   = __DIR__;
const PAGES  = ROOT . '/data/pages';
const INDEX  = ROOT . '/data/index.json';

/** 22 篇内置文档：id => [title, group, tags, markdown 正文] */
function builtinDocs(): array
{
    return [
        'doc-intro' => ['SinAI 开放平台简介', '开始使用', ['简介', '概览'], <<<'MD'
SinAI 是一个从零用 NumPy 实现的字符级语言模型，配合本地知识库与混合检索提供问答能力。API 使用与 OpenAI 兼容的格式，因此你可以直接用 OpenAI SDK 或任何兼容客户端接入，无需额外适配。

> 这是本地运行的小模型：答案来自内置常识、知识库检索与算式直算，思考链是流程轨迹的风格化展示。它不是通用大模型，复杂多跳问题请自行核对结果。

### 它能做什么

- **中文问答与常识**：内置常识库覆盖数学、化学、编程、英语等高频问法。
- **算式直算**：识别纯算式并直接计算，不依赖生成。
- **知识库检索**：CrossWOZ 转成的知识条目配合 bigram 检索与主题门禁，减少串台。
- **思维链推理**：理解 → 拆检索词 → 查知识库/网页 → 筛证据 → 抽答案，过程可展示。
- **深度思考展示**：把推理轨迹渲染成第一人称独白，DeepSeek 风格。

### 它不擅长什么

- 多跳推理、需要长上下文连贯理解的任务。
- 开放性创作、复杂代码生成、事实性要求高的专业领域。
- 字符级模型没有真正的词/子词语义，输出长度与稳定性有限。

### 整体架构

请求进入服务后按固定顺序路由：算式直算 → 内置常识 → 注入背景 → 知识库检索 → 语料兜底 → 模型生成 → 推理链路。命中即返回，不会继续往后走。

```
客户端 → HTTP 服务(api_server.py) → 鉴权 → 路由层(chat.py)
       → [算式 | 常识 | 知识库 | 生成 | 推理] → 用量记录 → 响应
```
MD
        ],
        'doc-quick' => ['快速开始', '开始使用', ['快速开始', '接入'], <<<'MD'
接入前先准备好三项配置：

| 参数 | 值 |
| --- | --- |
| base_url | `http://127.0.0.1:8765/v1`（按你的部署地址替换） |
| api_key | 在「API keys」页创建的 `sk-sinai-...` |
| model | `sinai-chat`（推理链）/ `sinai-reason`（深度引擎） |

**1.** 创建 API Key（见「API keys」页），完整 Key 只显示一次，请立即保存。

**2.** 设置环境变量 `SINAI_API_KEY`，然后发起一次对话请求：

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${SINAI_API_KEY}" \
  -d '{
        "model": "sinai-chat",
        "messages": [{"role": "user", "content": "水的化学式是什么"}],
        "stream": false
      }'
```

用 OpenAI SDK 更省事：

```python
from openai import OpenAI
import os
client = OpenAI(base_url="http://127.0.0.1:8765/v1",
                api_key=os.environ["SINAI_API_KEY"])
res = client.chat.completions.create(
    model="sinai-chat",
    messages=[{"role": "user", "content": "水的化学式是什么"}],
)
print(res.choices[0].message.content)
```

**3.** 查看响应：`choices[0].message.content` 是答案，`usage` 给出本次 token 数。
MD
        ],
        'doc-auth' => ['鉴权方式', '开始使用', ['鉴权', 'token'], <<<'MD'
所有调用都要在请求头带 `Authorization: Bearer <凭证>`。不同凭证的权限不同：

| 凭证 | 获取方式 | 可做的事 |
| --- | --- | --- |
| API Key | 「API keys」页创建 | 调用 `/api/ask`、`/api/reason`、`/v1/chat/completions` |
| 会话 token | 登录 `/api/login` 返回 | 问答 + 管理自己的 Key 与用量 |
| 主 token | 服务启动参数 `--token` | 全部权限，含管理员操作 |

> **注意**：API Key 只能用来问答，不能管理账号资源（创建/撤销 Key、查看用量）。长 Key 是给程序用的，人只需记用户名密码登录控制台。
MD
        ],
        'doc-concepts' => ['核心概念', '开始使用', ['概念', '原理'], <<<'MD'
理解下面几个概念，能帮你判断该用哪个端点、为什么这样路由。

### 字符级模型

SinAI 的词表以单个字符为单位（词表大小 2462），不是 BPE 子词。这意味着 1 token = 1 个字符，中文一个汉字就是一个 token。好处是词表极小、可完全从零训练；代价是语义粒度粗，长文本容易不稳定。

### 混合应答路由

问答不是纯生成，而是按优先级命中即返回：

| 顺序 | 环节 | 说明 |
| --- | --- | --- |
| 1 | 算式直算 | 纯算式交给计算器，结果确定，不走模型 |
| 2 | 内置常识 | COMMON_SENSE 中的高频问答精确命中 |
| 3 | 注入背景 | system 消息里用户明确提供的事实 |
| 4 | 知识库 | bigram 检索 + 主题门禁，从 CrossWOZ 条目取答案 |
| 5 | 模型生成 | 字符级 Transformer 自回归生成 |
| 6 | 推理链路 | 前面都没命中且开启推理时，走证据检索与抽取 |

### 知识库与主题门禁

知识条目来自 CrossWOZ 语料（38294 条）。检索要求问题与条目有 bigram 重叠且主题一致，避免 “python 是什么” 命中 “车型是#CX” 这类串台。内置常识只在得分接近最高分时才优先，否则让位给外部高分条目。

### 思维链与自言自语

推理链路按 “理解 → 拆词 → 检索 → 筛证据 → 抽答案” 执行，轨迹可返回。开启自言自语（默认）时，轨迹会用 DeepSeek 式第一人称独白渲染；蒸馏样本只作风格示范，不替代真实答案。
MD
        ],
        'doc-lang' => ['多语言示例', '开始使用', ['示例', '多语言'], <<<'MD'
下面给出几种常见语言的接入样例，都是非流式调用，替换 base_url 和 Key 即可运行。

### JavaScript / Node.js

```js
const res = await fetch(BASE + "/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json",
             "Authorization": "Bearer " + KEY },
  body: JSON.stringify({
    model: "sinai-chat",
    messages: [{ role: "user", content: "水的化学式是什么" }]
  })
});
const data = await res.json();
console.log(data.choices[0].message.content);
```

### Java（标准库 HttpClient）

```java
var body = """
  {"model":"sinai-chat","messages":[{"role":"user","content":"你好"}]}
  """;
var req = HttpRequest.newBuilder(URI.create(BASE + "/v1/chat/completions"))
  .header("Content-Type", "application/json")
  .header("Authorization", "Bearer " + KEY)
  .POST(HttpRequest.BodyPublishers.ofString(body)).build();
var resp = HttpClient.newHttpClient().send(req, HttpResponse.BodyHandlers.ofString());
System.out.println(resp.body());
```

### PHP（cURL）

```php
$ch = curl_init("http://127.0.0.1:8765/v1/chat/completions");
curl_setopt_array($ch, [
  CURLOPT_HTTPHEADER => ["Content-Type: application/json",
                         "Authorization: Bearer " . $KEY],
  CURLOPT_POST => true,
  CURLOPT_POSTFIELDS => json_encode(["model" => "sinai-chat",
    "messages" => [["role" => "user", "content" => "你好"]]]),
  CURLOPT_RETURNTRANSFER => true,
]);
$data = json_decode(curl_exec($ch), true);
echo $data["choices"][0]["message"]["content"];
```

### Go

```go
body, _ := json.Marshal(map[string]any{
  "model": "sinai-chat",
  "messages": []map[string]string{{"role": "user", "content": "你好"}},
})
req, _ := http.NewRequest("POST", BASE+"/v1/chat/completions", bytes.NewReader(body))
req.Header.Set("Content-Type", "application/json")
req.Header.Set("Authorization", "Bearer "+KEY)
resp, _ := http.DefaultClient.Do(req)
defer resp.Body.Close()
```

> 只用 OpenAI SDK 最省事：把 base_url 指到 `/v1`、api_key 填 Key 即可，不必手写 HTTP。
MD
        ],
        'doc-endpoints' => ['端点一览', 'API 参考', ['端点', '路由'], <<<'MD'
| 方法 | 路径 | 说明 | 鉴权 |
| --- | --- | --- | --- |
| GET | `/health` | 健康检查 | 会话/主 token |
| POST | `/api/register` | 注册账号 | 公开 |
| POST | `/api/login` | 登录取会话 token | 公开 |
| POST | `/api/newkey` | 创建 API Key | 登录/主 token |
| GET | `/api/keys` | 列出自己的 Key | 登录/主 token |
| POST | `/api/revoke` | 撤销 Key | 登录/主 token |
| GET | `/api/usage` | Token 用量统计 | 登录/主 token |
| POST | `/api/ask` | 混合应答 | Key/会话/主 token |
| POST | `/api/reason` | 思维链推理 | Key/会话/主 token |
| GET | `/v1/models` | 模型列表 | Key/会话/主 token |
| POST | `/v1/chat/completions` | 对话补全（支持 stream） | Key/会话/主 token |
MD
        ],
        'doc-chat' => ['对话补全', 'API 参考', ['chat', 'completions'], <<<'MD'
`POST /v1/chat/completions` 主要参数：

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| model | string | `sinai-chat` 或 `sinai-reason` |
| messages | array | role 为 system / user / assistant 的消息列表 |
| temperature | number | 采样温度，默认 0.8 |
| max_tokens | int | 最大生成字符数 |
| stream | bool | 是否流式返回（SSE） |
| think_aloud | bool | 为 true 时附带思考链 |

响应示例：

```json
{
  "id": "chatcmpl-sinai",
  "object": "chat.completion",
  "model": "sinai-chat",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "H₂O。"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
}
```
MD
        ],
        'doc-models' => ['模型列表', 'API 参考', ['模型', 'models'], <<<'MD'
`GET /v1/models` 返回当前服务可用的模型，格式与 OpenAI 一致。

```json
{
  "object": "list",
  "data": [
    {"id": "sinai-chat",   "object": "model", "owned_by": "sinai"},
    {"id": "sinai-reason", "object": "model", "owned_by": "sinai"}
  ]
}
```

| 模型 | 用途 | 特点 |
| --- | --- | --- |
| sinai-chat | 推理问答 | 走推理链（思考预算→验证→综合） |
| sinai-reason | 深度思考 | 走深度引擎，思考链在 reasoning_content 返回 |

两者底层是同一套权重（`chat_balanced.npz`），区别只在调用链，不是两份模型。模型名大小写敏感，写错会按默认模型处理。
MD
        ],
        'doc-ask' => ['自定义问答', 'API 参考', ['ask', '原生端点'], <<<'MD'
`POST /api/ask` 是 SinAI 原生端点，比 OpenAI 格式多了几个本地参数，适合需要控制随机种子的场景。

### 请求参数

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| question | string | 必填 | 用户问题，≤2000 字 |
| temperature | number | 0.8 | 采样温度，越高越随机 |
| seed | int | 42 | 随机种子，相同种子结果可复现 |
| max_new | int | 30 | 最多生成字符数 |
| instruction | string | — | 额外提示词/背景，见「提示词与背景注入」 |

```bash
curl -X POST http://127.0.0.1:8765/api/ask \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"question":"水的化学式是什么","seed":42,"max_new":30}'
```

### 响应

```json
{"answer": [["常识", "H₂O。"]]}
```

`answer` 是 `[来源, 文本]` 的列表，来源可能是常识 / 注入 / 知识库 / 语料 / 生成。`/v1/chat/completions` 会把这个结构包装成标准 message。
MD
        ],
        'doc-reason-api' => ['思维链推理', 'API 参考', ['reason', '推理'], <<<'MD'
`POST /api/reason` 显式走推理链路，返回答案与完整轨迹。

### 请求参数

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| question | string | 必填 | 要推理的问题 |
| use_web | bool | 服务端配置 | 是否联网检索证据 |
| instruction | string | — | 注入背景，作为高可信证据 |

```bash
curl -X POST http://127.0.0.1:8765/api/reason \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"question":"用了什么框架","use_web":false}'
```

### 响应结构

```json
{
  "answer": "…",
  "trace": [["理解", "…"], ["检索", "…"], ["证据", "…"]]
}
```

`trace` 是 `[阶段, 描述]` 列表。GUI 里能用 `/trace` 回看上一轮轨迹；API 里直接读这个字段。

> **注意**：联网检索结果请自行核对来源。推理是流程编排，不是模型真的 “想明白了”，多跳问题未必可靠。
MD
        ],
        'doc-reason' => ['深度思考', 'API 参考', ['reasoning', '思考链'], <<<'MD'
用 `model: "sinai-reason"` 或请求里加 `think_aloud: true` 即可开启。思考链出现在 `message.reasoning_content`，答案仍在 `content`。

```python
res = client.chat.completions.create(
    model="sinai-reason",
    messages=[{"role": "user", "content": "水的化学式是什么"}],
)
print(res.choices[0].message.reasoning_content)  # 思考链
print(res.choices[0].message.content)            # 答案
```

> 思考链是把检索与推理轨迹渲染成第一人称独白，只影响 “怎么说”，不改变答案来源。蒸馏样本来自 DeepSeek，但真实答案仍由本地检索与内置常识给出。
MD
        ],
        'doc-stream' => ['流式输出', 'API 参考', ['stream', 'SSE'], <<<'MD'
在 `/v1/chat/completions` 里设置 `"stream": true`，服务以 SSE（Server-Sent Events）逐块返回，格式与 OpenAI 一致。

```bash
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"sinai-chat","stream":true,
       "messages":[{"role":"user","content":"你好"}]}'
```

### 数据块格式

```
data: {"choices":[{"delta":{"content":"你"},"finish_reason":null}]}

data: {"choices":[{"delta":{"content":"好"},"finish_reason":null}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

客户端按行读取，逐个解析 `data:` 后的 JSON，遇到 `[DONE]` 结束。深度思考时首块可能带 `reasoning_content`。

> 推理链路内部串行执行避免共享随机状态竞争，所以流式首字节会等检索完成后才出现，不是逐字实时生成。
MD
        ],
        'doc-prompt' => ['提示词与背景注入', 'API 参考', ['system', '注入'], <<<'MD'
system 消息会被解析成三部分：**角色设定**、**事实背景**、**行为开关**。只有事实背景会作为证据参与回答。

### 会被识别的内容

| 类型 | 例子 | 效果 |
| --- | --- | --- |
| 角色设定 | “你是一个谨慎的编程助手” | 记录为人设，不当答案 |
| 行为约束 | “用中文回答”、“只能访问工作区” | 归为角色设定，不进证据 |
| 事实背景 | “SinAI 是用 NumPy 从零写的” | 注入为高可信证据 |
| 行为开关 | “请一步一步思考”、“自言自语” | 触发思考链，不当证据 |

```json
{
  "model": "sinai-chat",
  "messages": [
    {"role": "system", "content": "背景：SinAI 用 NumPy 从零实现"},
    {"role": "user",   "content": "它是什么写的"}
  ]
}
```

> **注意**：注入只对有实质内容的问题生效。像 “s”、“?” 这种没有实词的输入不会回显背景，会返回一句追问。这是为了防止提示词被原样当成答案吐出来。
MD
        ],
        'doc-account' => ['账号与登录', '控制台', ['账号', '登录', '注册'], <<<'MD'
控制台用用户名 + 密码注册登录，长 Key 只给程序调用，人不用记。

### 注册

```bash
curl -X POST http://127.0.0.1:8765/api/register \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"secret123"}'
→ {"token":"sess-…","username":"alice","is_admin":true}
```

用户名 3~20 位（字母、数字、`_`、`-`），密码至少 6 位。**第一个注册的账号自动成为管理员。**

### 登录与会话

```bash
curl -X POST http://127.0.0.1:8765/api/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"secret123"}'
→ {"token":"sess-…"}
```

返回的会话 token 放在 `Authorization: Bearer` 头里调用管理端点。会话在浏览器存于 sessionStorage，关闭标签页需重新登录。

### 当前身份

`GET /api/me` 返回 `{"logged_in":true,"username":"alice","is_admin":true}`；`POST /api/logout` 使会话失效。

> 密码用 PBKDF2 加盐哈希后存 `data/api_users.json`（已 gitignore），明文不落盘。首次注册请在你自己的服务器上做，别在公共实例上注册管理员。
MD
        ],
        'doc-keys' => ['API Key 管理', '控制台', ['key', '凭证'], <<<'MD'
Key 以 `sk-sinai-` 开头，只用来调用问答端点，不能管理账号资源。

### 创建

```bash
curl -X POST http://127.0.0.1:8765/api/newkey \
  -H "Authorization: Bearer $SESSION" -H "Content-Type: application/json" \
  -d '{"name":"我的应用","note":"可选备注"}'
→ {"name":"我的应用","key":"sk-sinai-…","masked":"sk-sinai-••••","created":…,
   "message":"请立即保存，完整 Key 只显示这一次"}
```

完整 Key **只返回这一次**，之后无法再查看。响应不含哈希与来源 IP。

### 列出与撤销

```
GET  /api/keys                       → {"count":1,"keys":[…]}   # 脱敏列表
POST /api/revoke  {"name":"我的应用"}  → {"name":"我的应用","revoked":true}
```

普通用户只能看/撤自己的 Key，管理员可操作全部。撤销后使用该 Key 的请求立即返回 401。

### 归属与用量

每个 Key 归属创建它的账号，用它发起的问答用量会记到该账号下。Key 的 `last_used` 字段记录最近一次使用时间。
MD
        ],
        'doc-usage-api' => ['用量查询', '控制台', ['用量', '统计'], <<<'MD'
`GET /api/usage` 返回当前账号（管理员为全部）的 token 用量统计。

```json
{
  "all_time": {"total_tokens": 12345, "calls": 88},
  "today":    {"total_tokens": 320,   "calls": 4},
  "by_day":   {"2026-12-12": {"total_tokens": 320, "calls": 4}},
  "recent":   [
    {"ts": 1797…, "endpoint": "/v1/chat/completions",
     "model": "sinai-chat", "prompt_tokens": 12,
     "completion_tokens": 4, "total_tokens": 16}
  ]
}
```

| 字段 | 说明 |
| --- | --- |
| all_time | 累计 token 数与调用次数 |
| today | 今天的 token 数与调用次数（按服务器本地时间） |
| by_day | 按日期分组的统计，供控制台画柱状图 |
| recent | 最近若干条调用明细 |

记录最多保留 5000 条，落盘于 `data/api_usage.json`，重启服务仍保留。API Key 只能问答、不能查用量；要查用量请用登录会话或主 token。
MD
        ],
        'doc-billing' => ['计费说明', '控制台', ['计费', '价格'], <<<'MD'
> **当前状态**：控制台的「充值」「账单」是静态演示页面，没有接入商户，不产生真实交易，也不会真实扣费。

### 计量口径

用量按 token 统计，本项目是字符级模型，1 token = 1 个字符。`prompt_tokens` 是输入字符数，`completion_tokens` 是输出字符数，两者相加为 `total_tokens`。

### 与大模型 token 的区别

常见大模型用 BPE 子词切分，一个中文词可能算 1~2 个 token，一个英文单词可能拆成多段。本项目的 token 是不可再分的字符，因此数字不能直接与大模型的 BPE token 对账。

### 价格展示

控制台用量页按每百万 token 估算金额，仅为展示用途。实际部署若要做计费，请自行接入商户并在服务端按 `/api/usage` 的数据结算。
MD
        ],
        'doc-usage' => ['Token 计量', '其他', ['token', '计量'], <<<'MD'
本项目是字符级模型，1 token = 1 个字符。每次问答的 `prompt_tokens` 与 `completion_tokens` 都按字符数统计，并记入「用量信息」页。这与大模型的 BPE token 不是同一口径，不能直接对账。
MD
        ],
        'doc-limits' => ['限流与安全', '其他', ['限流', '安全'], <<<'MD'
### 应用层限制

| 限制 | 阈值 |
| --- | --- |
| 请求体大小 | ≤ 64KB，超出返回 413 |
| 问题长度 | ≤ 2000 字 |
| Key 数量 | 每个账号总量 ≤ 100 |
| 创建 Key 频率 | 同一 IP 每分钟 ≤ 5 个，超出返回 429 |
| 用量记录 | 最多 5000 条，循环覆盖旧记录 |

### 鉴权边界

问答端点接受 API Key / 会话 token / 主 token；管理端点（建/列/撤 Key、看用量）只认会话或主 token。用 API Key 调管理端点会返回 403。

### 公网部署建议

- 服务默认只监听 `127.0.0.1`，不要直接 `0.0.0.0` 暴露。
- 加 HTTPS：用 Caddy / Nginx 反代，或 Cloudflare Tunnel，证书放在网关层。
- 给创建 Key 的页面加登录，避免被刷。
- 这些是应用层轻量限制，挡不住蓄意攻击，请在网关层补充限流与 WAF。
MD
        ],
        'doc-errors' => ['错误码', '其他', ['错误码', '排错'], <<<'MD'
| 状态 | code | 说明 |
| --- | --- | --- |
| 400 | `bad_request` | 参数缺失或格式错误 |
| 401 | `unauthorized` | 缺少或错误的凭证 |
| 403 | `forbidden` | 凭证有效但权限不足 |
| 404 | `not_found` | 路径不存在或资源未找到 |
| 413 | `payload_too_large` | 请求体超过 64KB |
| 429 | `rate_limited` | 触发限流，稍后重试 |
| 500 | `internal_error` | 服务内部错误 |

### 错误响应格式

```json
{
  "error": {
    "code": "unauthorized",
    "message": "缺少或错误的凭证"
  }
}
```

所有错误都返回 HTTP 状态码 + 上面的 JSON 结构。`code` 供程序判断，`message` 供人阅读，不要依赖 message 文案做逻辑。
MD
        ],
        'doc-faq' => ['常见问题', '其他', ['FAQ', '排错'], <<<'MD'
### 问什么都回同一段提示词？

早期版本的问题，已修复。行为约束句现在归为角色设定，不会当答案回显；无实词输入（如 “s”）会返回追问。

### Key 忘了怎么办？

完整 Key 只显示一次，无法找回。撤销旧的、重新创建一个即可。旧 Key 撤销后立即失效。

### 为什么相同问题答案不一样？

生成分支用随机采样。`seed` 相同（默认 42）、`temperature` 相同即可复现；命中常识/算式则本就确定。

### 怎么让回答带思考过程？

用 `model: "sinai-reason"`、`think_aloud: true`，或在 system 里写 “请一步一步思考”。思考链在 `reasoning_content`。

### 加语料/知识要重新训练吗？

不用。语料和知识库是运行时检索层，改完即时生效，不修改模型权重 `chat_balanced.npz`。

### 用量数字和别家对不上？

字符级 token 与 BPE token 口径不同，见「Token 计量」。这是正常差异，不是统计错误。
MD
        ],
        'doc-glossary' => ['术语表', '其他', ['术语', '词汇'], <<<'MD'
| 术语 | 含义 |
| --- | --- |
| 字符级模型 | 以单个字符为词元的语言模型，本项目的底层模型 |
| token | 本项目中等于一个字符，是计量与生成的最小单位 |
| 混合应答 | 按算式→常识→注入→知识库→生成→推理的优先级路由 |
| COMMON_SENSE | 内置常识库，高频问答直接命中 |
| bigram | 相邻两字符组成的片段，用于知识库检索匹配 |
| 主题门禁 | 要求问题与知识条目主题一致才采用，防串台 |
| 思维链 / CoT | 把推理过程展开成可读步骤或第一人称独白 |
| reasoning_content | OpenAI 风格响应里承载思考链的字段 |
| API Key | `sk-sinai-` 前缀的程序调用凭证 |
| 会话 token | `sess-` 前缀的登录态凭证 |
| 主 token | 服务启动 `--token` 指定的管理员凭证 |
| SSE | Server-Sent Events，流式输出使用的协议 |
MD
        ],
    ];
}

function now(): string
{
    return gmdate('Y-m-d\TH:i:s\Z');
}

@mkdir(PAGES, 0775, true);
@mkdir(dirname(INDEX), 0775, true);

$force = in_array('--force', $argv ?? [], true);
$existing = is_file(INDEX) ? (json_decode((string) file_get_contents(INDEX), true) ?: []) : [];
if (!empty($existing['pages']) && !$force) {
    fwrite(STDERR, "文档库已有内容，跳过种子导入（用 --force 强制覆盖）\n");
    exit(0);
}

$index = ['pages' => []];
foreach (builtinDocs() as $id => [$title, $group, $tags, $body]) {
    $stamp = now();
    $front = "---\n"
        . "title: " . $title . "\n"
        . "group: " . $group . "\n"
        . "tags: [" . implode(',', $tags) . "]\n"
        . "order: 0\n"
        . "---\n\n";
    file_put_contents(PAGES . '/' . $id . '.md', $front . trim($body) . "\n", LOCK_EX);
    $index['pages'][$id] = [
        'title'    => $title,
        'group'    => $group,
        'tags'     => $tags,
        'author'   => 'SinAI',
        'created'  => $stamp,
        'modified' => $stamp,
    ];
}
file_put_contents(INDEX, json_encode($index, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES), LOCK_EX);
echo "已导入 " . count($index['pages']) . " 篇文档到 " . PAGES . "\n";
