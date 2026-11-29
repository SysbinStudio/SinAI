# SinAI CE 社区版（0.2.0-ce）

**社区维护词表的版本。** 核心代码与主线一致，但不内置固定词表：`community/vocab.json` 是否存在、里面有哪些字符，由社区决定。切到主线（`main`，`0.1.0`）可查看带 CrossWOZ 语料和训练权重的标准版。

两个纯 NumPy 手写模型：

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

# 测试
python -m unittest discover -s tests -v
```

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

## 能力与边界

- 仍是**字符级**小模型，不是通用智能；语料决定它能聊什么。
- 对话应答是检索 + 生成混合：有知识命中直接给知识库答案；生成不合格就退回语料检索。大多数回复来自 `[知识库]` / `[语料]`，这是刻意的取舍。
- 72B 配置只是架构支持（精确参数量计算 + memmap 分片），这台 8GB 机器跑不动；详见主线 README 的规模章节。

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
chat.py / chat_window.py / run.py / prepare_crosswoz.py
tests/                # 梯度校验、语料接入、规模配置测试
```
