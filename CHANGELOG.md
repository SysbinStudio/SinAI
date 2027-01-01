# Changelog

`main` 与 `pak` 是 0.2.1 标准版；`ce-community` 是 0.2.0-ce 社区版（词表由社区贡献）。

## 0.2.1

### Fixed
- Output Guard 误杀数学原理阐释（「1+1为什么等于2」被判答非所问）；区分「真拦截」与「兜底口径规范化」，不再把规范化误报成「输出未通过安全校验，已拦截」。
- 逻辑推导层新增确定性数学常数精确计算：用 Decimal + Machin 公式算圆周率 π（及自然常数 e）小数点后 N 位，覆盖「圆周率前 20 位」「计算圆周率前 15 位」等问法，并同时给出含整数位的口径，不再走 Web 检索或报未找到。
- 证据门槛：问「前 N 位」时要求证据含对应长度数字串；天气/气温类实时问句过滤网站宣传语，不再拿「2345天气预报提供24小时查询服务」当答案。
- 闲聊语料不再接问句（「明天天气怎么样」回「是啊适合出去走走」）；普通对话遇实时信息明确说明能力边界；收录「从河南到北京哪种交通工具最方便」等稳定常识。
- 思考链渲染：失败/告知类与内置逻辑推导的「综合」节点不再套「好，我把最贴切的那句拿出来。」。

## 0.2.0

### Added
- 标准 Python 打包：`pyproject.toml`、8 个 `sinai-*` 命令行入口、安装态路径兼容（`sinai_nn/paths.py` 按当前工作目录定位 `checkpoints/` 与 `data/`），支持 `pip install .` 与 `pip install "git+https://github.com/SysbinStudio/SinAI.git@pak"`。
- 自建 PEP 503 包源 `www/pypak/`（SysbinPyPak）：WebWiki 风格页面、bash 高亮、sha256 校验、wheel 上传页与 `tools/mirror_deps.py` 依赖镜像脚本；已镜像 `numpy 2.2.6` 常用平台 wheel，支持一条 `pip install -i` 装完本体与依赖。
- 训练预设 `big` / `plus`（24GB 显存可跑 plus），GPU 最优快照改存 CPU 以避 OOM；修复无 `--resume` 时中断写假完成断点、CuPy 恢复参数上传。
- 闲聊快速路径与推理链返回 `chitchat_reply`，Output Guard 放行寒暄映射，修复「你好」被兜底为「没有找到可靠证据」。
- PHP 驱动后台文档系统：`docs-php/api.php`（纯 PHP 8.x，无框架）管理 22 篇 API 文档，存 `data/pages/*.md` + `index.json` + 历史版本（参考文件型 Wiki）；管理员可在控制台「接口文档」页在线新增/编辑/删除 Markdown 文档，改动即时生效。鉴权复用主服务 `data/api_users.json` 的会话 token 与管理员标记，无需二次登录；读公开、写仅管理员，CORS 只放行本机 8765/8001。`docs-php/seed.php` 首次导入种子（不覆盖在线修改）；`start_platform.bat` 一键起 API + 文档两个服务；`api_server.py` 新增同源 `/vendor/*.js` 白名单路由提供 marked/DOMPurify。
- 开放平台账号系统：`sinai_nn/chat/users.py`，用户名 + 密码注册/登录（PBKDF2 加盐哈希，存 `data/api_users.json` gitignore），首个注册用户为管理员；会话 token 落盘免重复登录。新增 `POST /api/register|login|logout`、`GET /api/me`。管理端点（建/列/撤 Key、看用量）只认登录会话或主 token，纯 API Key 不可管理账号。
- Token 用量统计：`sinai_nn/chat/usage.py` 真实记录每次问答的 prompt/completion token（按字符计）并按账号归属，落盘 `data/api_usage.json`（gitignore）；新增 `GET /api/usage`（今日/累计、按模型/按日、最近明细）。
- DeepSeek 风格控制台重构为多页单应用：登录/注册 → 用量信息（真实图表与明细）、API keys、充值（静态演示）、账单（静态演示）、接口文档六视图，侧栏与深色配色对齐 platform.deepseek.com；Key 归属登录账号，管理员看全部。
- API Key 自助创建与管理：用户 Key 可调用问答端点，登录会话/主 token 独占建/列/撤；Key 只存 SHA-256 哈希于 `data/api_keys.json`（gitignore），明文仅创建时返回一次。
- 单文件 `web/newkey.php`（服务端 curl 转发 `/api/newkey`）。
- 自言自语式思考链：推理轨迹渲染成第一人称内心独白（默认），窗口 `/cot on|off` 切换；CLI `chat.py reason --monologue`；API `think_aloud` 或 `sinai-reason` 走 OpenAI 风格的 `message.reasoning_content`。
- 思考链蒸馏 `distill_cot.py`：用 DeepSeek thinking 模式产出「问题 → reasoning_content → 答案」样本库 `data/distilled_cot.json`（gitignore）；相似问题借一段 DS 思路做风格示范，`sinai_nn/chat/cot.py` 负责匹配与渲染，不拿蒸馏答案冒充检索结果。
- 提示词注入：OpenAI 端点的 `system` 消息、自定义端点的 `instruction` 字段现在真正生效——实质背景作为高权重证据参与作答，角色套话只当角色；「一步一步思考」「简洁」「详细」等行为开关自动切换推理与生成长度。
- 训练结束恢复原始 loss 最低点权重（而不是最后一步），断点新增 `bp{i}` 快照与 `best_raw` 字段；可选 `--early-stop-patience N` 早停，默认关闭（单步 loss 噪声会在真正最低点前误停）。
- `plot_training.py`：从断点 history 生成 Loss / PPL 交互曲线（单文件 HTML，可导出 SVG），零新增依赖。
- 算式直接计算：AST 白名单解析，不执行任意代码；`1+1`、`sqrt(9)+1`、中文问法和全角符号均可识别，回复标 `[计算]`。
- 对话上下文从 8 轮扩到 20 轮；旧对话压成摘要而不是丢弃，新增 `/compact`、`/context`、`/save`、`/load`。
- 对话历史存到 `data/chat_history.json`，启动时自动恢复；异常写入 `data/chat.log`。
- 检索词同义扩展（如「怎么」→「方法 步骤」）和来源可信度排序（百科/官方加权，文库/营销降权）。
- `/url` 读取用户给的公开网页；推理模式遇到 URL 会作为高权重证据。仅允许 http/https，拒绝内网 IP、域名解析到内网、重定向绕过与超大响应。
- `/web on|off` 持久保存到 `data/chat_settings.json`，下次启动自动恢复；`--auto-reason` 可临时强制开启。
- Windows 一键启动脚本 `start_chat.bat`。
- GitHub Actions 自动跑单元测试，新增 `MODEL_CARD.md`、`CONTRIBUTING.md`（main 标准版通用贡献指南）。
- 三个训练工作流：手动短时段训练、每周 tiny 试跑、手动分段接力（断点 artifact）；`chat.py train --checkpoint-out` 在段末写完整断点。

### Changed
- Web 来源不再打印原始百分号 URL，改为解码后的「域名 + 路径尾部」。
- 推理轨迹在算式命中时跳过检索与拆解，如实体答/常识命中一样如实标注来源。
- 对话窗口 banner 增加 `[计算]` 标注。

### Fixed
- 提示词注入不再把整段 system 提示词回显成答案：`parse_instruction` 把「你是…助手 / 使用工具前 / 用中文回答」等行为约束归为角色设定而非背景知识；注入前校验问题有无实词，「s」这类空输入直接给追问短句。
- 知识库检索要求主题 bigram 重叠，挡掉「python是什么？」→「车型是#CX」这类误命中。
- `/reason` 对闲聊句不再搜同名电影；整句只命中同名网页标题时放弃作答。
- 「几个 / 几」识别为事实类问题，高频常识走内置表而非不可靠的 Bing 召回。

## 0.2.0-ce

- 社区版：`community/vocab.json` 热加载，词表交给社区维护。
- 同步 main 的检索、推理、算式与上下文能力。

## 0.1.0

- 纯 NumPy 多任务网络（回归 / 二分类 / 三分类共享主干）与梯度数值校验。
- 字符级 Transformer 对话模型、CrossWOZ 语料接入、知识库/语料兜底。
- 思维链 + Web 检索推理、断点续训、可选 CuPy 后端。
