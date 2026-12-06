"""用 DeepSeek API 做数据蒸馏：让大模型批量产出中文问答对，扩本项目的知识库。

这不是严格意义上的 logit 蒸馏（DeepSeek 的 BPE token 和本项目的字符词表对不上），
而是把大模型当「数据工厂」：生成 → 校验 → 去重 → 合并进 crosswoz_knowledge.json。

用法：
    export DEEPSEEK_API_KEY=sk-xxxx          # Windows PowerShell: $env:DEEPSEEK_API_KEY="sk-xxxx"

    python distill.py --count 50 --topic 生活常识          # 生成到临时文件，先看一眼
    python distill.py --count 50 --topic 生活常识 --apply   # 确认后合并进知识库
    python distill.py --count 50 --dry-run                  # 不调用 API，只打印将发送的请求

设计原则：
- API key 只从环境变量读，绝不写进代码或参数；
- 生成结果先落到 data/distilled_knowledge.json，--apply 才合并；
- 合并时按「问题」去重，已有的条目不覆盖；
- 纯标准库（urllib），和项目零第三方依赖的风格一致。
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from sinai_nn.paths import PROJECT_ROOT

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
KEY_ENV = "DEEPSEEK_API_KEY"
DISTILL_OUT = os.path.join(PROJECT_ROOT, "data", "distilled_knowledge.json")
KNOWLEDGE_PATH = os.path.join(PROJECT_ROOT, "data", "crosswoz", "crosswoz_knowledge.json")

SYSTEM_PROMPT = (
    "你是中文问答知识库的编写助手。按用户给的主题，产出一组适合放进问答知识库的"
    "「问题 → 答案」条目。要求：问题用自然的中文问法，答案准确、简洁、不超过 80 字，"
    "只做有明确答案的事实性问答，不编造。必须只输出一个 JSON 对象，"
    "格式为 {\"items\": [{\"q\": \"问题\", \"a\": \"答案\"}, ...]}，不要输出其它文字。"
)


def build_user_prompt(count, topic):
    return (f"主题：{topic}\n"
            f"请生成 {count} 条中文问答条目，严格按系统要求的 JSON 格式输出。")


def call_api(api_key, count, topic, timeout=120, max_retries=2):
    """调用 DeepSeek chat/completions，返回 (内容文本, usage)。

    非思考模式（thinking.type=disabled）：蒸馏只需要最终答案，思考 token 是白花钱。
    遇到 429 / 5xx 做指数退避重试。
    """
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(count, topic)},
        ],
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "temperature": 0.8,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            API_URL, data=body, method="POST",
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            choice = data["choices"][0]
            content = choice["message"]["content"]
            return content, data.get("usage", {})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            last_error = f"HTTP {exc.code}: {detail}"
            if exc.code == 401:
                raise ValueError("API key 无效或已过期，请检查 DEEPSEEK_API_KEY") from exc
            if exc.code == 402:
                raise ValueError("DeepSeek 账户余额不足，请先充值") from exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                break
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == max_retries:
                break
        time.sleep(2 ** attempt)
    raise RuntimeError(f"DeepSeek API 调用失败：{last_error}")


def parse_items(content):
    """解析模型输出的 JSON，返回合法的 [(问题, 答案), ...]。

    模型偶尔会包 ```json 代码块或在 JSON 前后加说明，这里做容错。
    """
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型输出里没有找到 JSON 对象")
    data = json.loads(text[start:end + 1])
    raw = data.get("items") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        raise ValueError("JSON 里没有 items 列表")
    items = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        question = str(entry.get("q", "")).strip()
        answer = str(entry.get("a", "")).strip()
        if not question or not answer or len(question) > 80 or len(answer) > 200:
            continue
        if "?" not in question and "？" not in question:
            continue
        items.append((question, answer))
    return items


def load_existing():
    if not os.path.exists(KNOWLEDGE_PATH):
        return []
    with open(KNOWLEDGE_PATH, encoding="utf-8") as handle:
        return [tuple(pair) for pair in json.load(handle) if len(pair) >= 2]


def apply_items(items):
    """把新条目合并进知识库，按问题去重，返回实际新增条数。"""
    existing = load_existing()
    seen = {question for question, _ in existing}
    added = 0
    merged = list(existing)
    for question, answer in items:
        if question in seen:
            continue
        seen.add(question)
        merged.append((question, answer))
        added += 1
    os.makedirs(os.path.dirname(KNOWLEDGE_PATH), exist_ok=True)
    with open(KNOWLEDGE_PATH, "w", encoding="utf-8") as handle:
        json.dump([list(item) for item in merged], handle, ensure_ascii=False, indent=0)
    return added


def main(argv=None):
    parser = argparse.ArgumentParser(description="用 DeepSeek 批量生成中文问答对扩知识库")
    parser.add_argument("--count", type=int, default=50, help="本次生成条数（默认 50）")
    parser.add_argument("--topic", default="生活常识", help="生成主题（默认：生活常识）")
    parser.add_argument("--dry-run", action="store_true", help="不调用 API，只打印请求内容")
    parser.add_argument("--apply", action="store_true", help="把生成结果合并进知识库")
    parser.add_argument("--apply-only", action="store_true",
                        help="不调用 API，直接合并上次生成的 data/distilled_knowledge.json")
    args = parser.parse_args(argv)

    if args.count < 1 or args.count > 500:
        parser.error("--count 需在 1 到 500 之间")

    if args.dry_run:
        print("=== system ===\n" + SYSTEM_PROMPT)
        print("\n=== user ===\n" + build_user_prompt(args.count, args.topic))
        return 0

    if args.apply_only:
        if not os.path.exists(DISTILL_OUT):
            print(f"没有生成文件 {DISTILL_OUT}，请先正常跑一次生成", file=sys.stderr)
            return 1
        with open(DISTILL_OUT, encoding="utf-8") as handle:
            items = [tuple(pair) for pair in json.load(handle) if len(pair) >= 2]
        if not items:
            print("生成文件里没有有效条目", file=sys.stderr)
            return 1
        added = apply_items(items)
        print(f"已合并 {len(items)} 条候选，新增 {added} 条（重复问题跳过）")
        return 0

    api_key = os.environ.get(KEY_ENV, "").strip()
    if not api_key:
        print(f"请先设置环境变量 {KEY_ENV}（不要写进代码或命令行参数）", file=sys.stderr)
        return 2

    print(f"正在调用 DeepSeek（{MODEL}）生成 {args.count} 条「{args.topic}」问答…")
    content, usage = call_api(api_key, args.count, args.topic)
    items = parse_items(content)
    if not items:
        print("模型没有返回有效问答，未改动任何文件", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(DISTILL_OUT), exist_ok=True)
    with open(DISTILL_OUT, "w", encoding="utf-8") as handle:
        json.dump([list(item) for item in items], handle, ensure_ascii=False, indent=2)
    print(f"已生成 {len(items)} 条 → {DISTILL_OUT}")
    for question, answer in items[:5]:
        print(f"  {question} → {answer}")
    if len(items) > 5:
        print(f"  … 其余 {len(items) - 5} 条见文件")

    if usage:
        print(f"token 用量：输入 {usage.get('prompt_tokens', '?')} / "
              f"输出 {usage.get('completion_tokens', '?')}")

    if args.apply:
        added = apply_items(items)
        print(f"已合并进知识库，新增 {added} 条（重复问题跳过）")
    else:
        print("未合并。确认无误后用 --apply-only 合并，不用再花 API 额度。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
