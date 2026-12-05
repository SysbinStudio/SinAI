# SinAI 模型卡

## 基本信息

- **模型**：字符级 Transformer（纯 NumPy 手写 Layer / Attention / Optimizer）
- **推荐预设**：`balanced` — 27,776,414 参数，dim 512 / 8 层 / 8 头 / FFN 2048 / max_seq 96 / float32
- **训练数据**：CrossWOZ 对话语料（约 7.8 万行）+ 项目内置对话/知识条目
- **训练配置**：800 步，batch 16，seq 48，余弦学习率衰减，最佳平滑权重恢复
- **产物**：`checkpoints/chat_balanced.npz`（约 111 MB，不入库，可本地训练重建）

## 能做什么

- 中文短对话接话、CrossWOZ 领域内的简单问答
- 知识库 / 内置常识 / 语料 / Web 证据的混合应答，并标注来源
- 算式直接计算（AST 白名单，不执行任意代码）
- 读取用户给的公开 URL（仅 http/https，拒绝内网地址），作为推理证据
- 断点续训、依赖注入的离线测试、可选 CuPy 后端

## 不能做什么

- **不是通用聊天模型**：字符级 + 任务型语料，生成经常不通顺；百科/常识问题主要靠检索和内置表
- **没有语义理解**：检索靠字符 bigram，Web 靠公开 Bing 结果页解析，不是语义搜索
- **上下文有限**：模型 `max_seq=96`，窗口通过「摘要 + 最近几轮」控制长度；`72B` 只是架构配置，不代表能在本机训练
- **只覆盖中文为主**：英文输入走安全提示，不做多语种生成
- **网络不稳定**：Bing 改版或反爬会导致 Web 检索降级到离线知识库

## 使用

```bash
python chat_window.py --model checkpoints/chat_balanced.npz
python chat.py ask "车型是什么？" --model checkpoints/chat_balanced.npz
python chat.py reason "Python 是什么" --show-trace
```

## 数据与伦理

- 训练语料来自公开 CrossWOZ 数据集；Web 检索只读公开 Bing 结果页，不翻页、不登录、不绕过权限。
- 网页证据只是字符匹配排序，不保证正确或不过时；回答会附来源，请自行核对。
- 项目尚未声明开源许可证；再分发或商用前请与作者确认。

## 验证

- `python -m unittest discover -s tests`：覆盖梯度数值校验、检索门禁、推理轨迹、算式计算、断点续训等。
- 没有标准 benchmark 分数；能力边界以本卡「不能做什么」为准。
