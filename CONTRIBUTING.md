# 贡献指南：词表交给社区

CE 社区版（`ce-community` 分支，版本 `0.2.0-ce`）**不内置固定词表**。字符表由社区通过 `community/vocab.json` 维护——这是这一版的核心设计：核心代码保持稳定，词表与覆盖范围的扩展交给社区。

## 怎么贡献词表

1. 从 `community/vocab_template.json` 复制一份为 `community/vocab.json`；
2. 在 `chars` 里添加单个字符，可以是汉字、标点、字母、数字或符号；
3. 填好 `source`（语料来源与许可）和 `contributors`；
4. 本地验证：

   ```bash
   python -m unittest discover -s tests -v
   python chat.py train --steps 50 --log-every 25
   ```

5. 向 `ce-community` 分支提交 Pull Request，说明新增字符覆盖的场景和语料来源。

## 规则

- `chars` 中每项必须是**长度 1 的字符串**，不接受词语、空白字符或控制字符；加载器会自动过滤不合法项。
- 不要提交受版权保护的原始语料；只提交字符表和来源说明。
- 扩词表会增大输出头和存储开销（`dim × vocab`），请在 PR 里写明新增字符数量。
- 改了分词器就要重训模型：`python chat.py train`，旧 checkpoint 的字符表与新词表不兼容。
- 学术/公开语料请注明出处，例如 CrossWOZ 的官方仓库与论文。

## 其他贡献

语料转换脚本 `prepare_crosswoz.py`、知识库条目 `sinai_nn/chat/data.py` 里的 `BASE_KNOWLEDGE`、测试、文档都欢迎 PR。核心前向/反向传播改动请附数值梯度校验结果。
