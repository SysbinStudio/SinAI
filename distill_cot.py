"""蒸馏 DeepSeek 的思考链：问题 → 第一人称推理 → 答案。

和 distill.py 的区别：
- distill.py 只蒸最终答案（关思考，便宜），扩的是知识库；
- 本脚本开 thinking 模式，取 message.reasoning_content，存成独立的
  「思考链样本库」data/distilled_cot.json，用来给本项目的推理模式
  提供 DS 风格的自言自语示范，不混进 bigram 知识库。

注意：思考 token 也计费，且 reasoning_effort=high 更贵。key 只从
环境变量 DEEPSEEK_API_KEY 读，绝不写进代码或命令行参数。

用法：
    export DEEPSEEK_API_KEY=sk-xxxx
    python distill_cot.py --count 10 --dry-run          # 不花钱，看种子问题
    python distill_cot.py --count 40 --topic 编程        # 蒸 40 条
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

from sinai_nn.paths import PROJECT_ROOT

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
KEY_ENV = "DEEPSEEK_API_KEY"
COT_OUT = os.path.join(PROJECT_ROOT, "data", "distilled_cot.json")
KNOWLEDGE_PATH = os.path.join(PROJECT_ROOT, "data", "crosswoz", "crosswoz_knowledge.json")

SYSTEM_PROMPT = (
    "回答用户的问题。要求：最终答案用自然的中文，准确、简洁、不超过 120 字，"
    "不要用 markdown 标题或列表符号，不要复述问题。"
    "思考过程不要限制语言：中文或英文都可以，哪种让你推得更准确就用哪种。"
)

# 内置种子问题：覆盖编程、英语、常识与需要多步思考的问题，
# 保证蒸出来的思考链有代表性，不依赖知识库里的 CrossWOZ 模板。
SEED_QUESTIONS = {
    "编程": [
        "Python 里可变对象和不可变对象有什么区别？",
        "为什么 Python 的列表推导式有时比 for 循环慢？",
        "浅拷贝和深拷贝有什么区别？",
        "Python 的生成器有什么用？",
        "装饰器的执行顺序是怎样的？",
        "什么是闭包，它和函数有什么关系？",
        "递归函数为什么会栈溢出？",
        "字典的键为什么必须可哈希？",
        "GIL 对多线程有什么影响？",
        "面向对象里继承和组合该怎么选？",
        "HTTP 状态码 401 和 403 有什么区别？",
        "JSON 和字典有什么不同？",
        "Git 的 rebase 和 merge 有什么区别？",
        "SQL 里 INNER JOIN 和 LEFT JOIN 有什么区别？",
        "时间复杂度 O(n) 和 O(log n) 差在哪？",
    ],
    "英语": [
        "英语里 affect 和 effect 有什么区别？",
        "为什么英文单词的过去式有时加 ed 有时不规则？",
        "英语的虚拟语气该怎么用？",
        "apple 和 apple tree 里的 apple 词性一样吗？",
        "英文中 phrasal verb 和普通动词有什么区别？",
        "翻译成英文：我昨天去了图书馆。",
        "英语元音字母有哪些？",
        "为什么有些英文单词结尾的 e 不发音？",
    ],
    "常识": [
        "为什么天空是蓝色的？",
        "素数是什么？",
        "为什么月亮会有阴晴圆缺？",
        "人体最大的器官是什么？",
        "太阳系最大的行星是什么？",
        "水的化学式是什么？",
        "为什么冬天呼出的气会变成白雾？",
        "光速是多少？",
        "为什么圆盘转动时会看起来倒转？",
        "人为什么需要睡觉？",
    ],
    "推理": [
        "如果所有 A 都是 B，所有 B 都是 C，那么所有 A 都是 C 吗？",
        "一根绳子对折三次后有几段？",
        "三个人握手，一共握几次？",
        "鸡兔同笼：头 35 个，脚 94 只，各有几只？",
        "为什么日出和日落的天空是红色的？",
        "时钟三点十五分，时针和分针夹角多少度？",
        "抛硬币连续五次正面，第六次正面的概率更大吗？",
        "为什么海水是咸的？",
    ],
    "科学": [
        "为什么磁铁能吸铁但不能吸铝？",
        "声音在真空里能传播吗？",
        "为什么冰会浮在水面上？",
        "原子核由什么组成？",
        "什么是光合作用？",
        "为什么彩虹是七种颜色？",
        "电流的方向是怎么规定的？",
        "为什么金属会导热？",
        "什么是黑洞？",
        "DNA 双螺旋结构是谁发现的？",
        "为什么花朵有不同颜色？",
        "摩擦力的作用是什么？",
    ],
    "数学": [
        "为什么 0 不能做除数？",
        "圆周率 pi 是无理数吗？",
        "什么是勾股定理？",
        "为什么负数乘负数得正数？",
        "斐波那契数列是什么？",
        "什么是质数筛法？",
        "排列和组合有什么区别？",
        "为什么三角形内角和是 180 度？",
        "什么是对数？",
        "二项式定理是什么？",
    ],
    "生活": [
        "为什么切洋葱会流泪？",
        "为什么热水瓶能保温？",
        "为什么肥皂能去油污？",
        "为什么面包放久了会变硬？",
        "为什么冰箱冷藏室温度是 4 度左右？",
        "为什么微波炉不能放金属？",
        "为什么晒太阳皮肤会变黑？",
        "为什么运动后会肌肉酸痛？",
        "为什么喝咖啡会提神？",
        "为什么打哈欠会传染？",
    ],
    "历史": [
        "秦始皇统一了哪些制度？",
        "丝绸之路是什么时候开通的？",
        "工业革命为什么发生在英国？",
        "文艺复兴的核心思想是什么？",
        "为什么罗马帝国会分裂？",
        "甲骨文是什么？",
        "科举制度是什么时候建立的？",
        "第一次世界大战的导火索是什么？",
    ],
    "编程进阶": [
        "REST API 和 GraphQL 有什么区别？",
        "为什么数据库需要索引？",
        "什么是事务的 ACID 特性？",
        "TCP 和 UDP 有什么区别？",
        "为什么需要设计模式？",
        "单例模式有什么坑？",
        "什么是时间复杂度里的均摊分析？",
        "协程和线程有什么区别？",
        "为什么 Python 的 GIL 影响 CPU 密集任务？",
        "缓存穿透和缓存击穿有什么区别？",
    ],
}

# 从知识库补问题时排除的 CrossWOZ 领域词（这些模板问题不适合蒸思考链）
_DOMAIN_BLOCK = (
    "酒店", "景点", "餐馆", "博物馆", "地铁", "出租", "门票", "房价", "车型",
    "酒吧", "夜店", "飞机票", "入住", "退房", "饭庄", "餐厅", "人均", "几星",
    "星级", "地址", "电话", "给我发", "发一下", "预订", "订餐", "订房", "价位",
    "多少钱", "怎么走", "离这", "附近", "营业时间", "开放时间", "烧麦", "大厦",
    "推荐菜", "爆肚", "菜品", "好吃吗", "味道", "订位", "排队", "几楼", "好吃不",
)


def is_domain_question(question):
    """CrossWOZ 的酒店/餐厅/景点口语问句不适合当思考链种子。"""
    text = str(question or "")
    return any(word in text for word in _DOMAIN_BLOCK)


def pick_questions(count, topic=""):
    """按主题取种子问题；不够再从知识库补高质量问题。"""
    pool = []
    if topic and topic in SEED_QUESTIONS:
        pool = list(SEED_QUESTIONS[topic])
    elif topic:
        pool = [q for questions in SEED_QUESTIONS.values() for q in questions
                if topic.lower() in q.lower()]
    else:
        pool = [q for questions in SEED_QUESTIONS.values() for q in questions]
    if len(pool) >= count:
        return pool[:count]

    seen = set(pool)
    if os.path.exists(KNOWLEDGE_PATH):
        with open(KNOWLEDGE_PATH, encoding="utf-8") as handle:
            pairs = json.load(handle)
        candidates = []
        for question, _ in pairs:
            question = str(question).strip()
            if (question in seen or not question.endswith(("？", "?"))
                    or len(question) > 40 or len(question) < 6):
                continue
            if is_domain_question(question):
                continue
            candidates.append(question)
        # 打散后再取，避免补进来的全是同一主题（知识库是按批追加的）
        random.Random(42).shuffle(candidates)
        pool.extend(candidates)
    return pool[:count]


def call_api(api_key, question, effort="high", timeout=180, max_retries=2):
    """开思考模式问一题，返回 (思考链, 答案, usage)。"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": question}],
        "thinking": {"type": "enabled"},
        "reasoning_effort": effort,
        "max_tokens": 4000,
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
            message = data["choices"][0]["message"]
            return (message.get("reasoning_content") or "").strip(), \
                   (message.get("content") or "").strip(), data.get("usage", {})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            last_error = f"HTTP {exc.code}: {detail}"
            if exc.code == 401:
                raise ValueError("API key 无效或已过期") from exc
            if exc.code == 402:
                raise ValueError("DeepSeek 余额不足") from exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                break
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == max_retries:
                break
        time.sleep(2 ** attempt)
    raise RuntimeError(f"DeepSeek API 调用失败：{last_error}")


def load_existing():
    if not os.path.exists(COT_OUT):
        return []
    with open(COT_OUT, encoding="utf-8") as handle:
        return json.load(handle)


def save_items(items):
    os.makedirs(os.path.dirname(COT_OUT), exist_ok=True)
    with open(COT_OUT, "w", encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description="蒸馏 DeepSeek 思考链样本库")
    parser.add_argument("--count", type=int, default=20, help="本次蒸几条（默认 20）")
    parser.add_argument("--topic", default="", help="主题：编程 / 英语 / 常识 / 推理，留空混着来")
    parser.add_argument("--effort", choices=["low", "high", "max"], default="high",
                        help="思考强度，越高越贵（默认 high）")
    parser.add_argument("--dry-run", action="store_true", help="只列种子问题，不调用 API")
    args = parser.parse_args(argv)

    if not 1 <= args.count <= 2000:
        parser.error("--count 需在 1 到 2000 之间")

    questions = pick_questions(args.count, args.topic)
    if args.dry_run:
        for index, question in enumerate(questions, 1):
            print(f"{index:>3}. {question}")
        return 0

    api_key = os.environ.get(KEY_ENV, "").strip()
    if not api_key:
        print(f"请先设置环境变量 {KEY_ENV}", file=sys.stderr)
        return 2

    items = load_existing()
    seen = {item["q"] for item in items if isinstance(item, dict) and "q" in item}
    total_in = total_out = total_reason = 0
    added = 0
    for index, question in enumerate(questions, 1):
        if question in seen:
            print(f"[{index}/{len(questions)}] 跳过（已蒸过）：{question}")
            continue
        print(f"[{index}/{len(questions)}] 蒸：{question}")
        try:
            reasoning, answer, usage = call_api(api_key, question, args.effort)
        except (ValueError, RuntimeError) as exc:
            print(f"  失败：{exc}", file=sys.stderr)
            break
        if not reasoning or not answer:
            print("  跳过：思考链或答案为空", file=sys.stderr)
            continue
        items.append({"q": question, "reasoning": reasoning, "a": answer})
        seen.add(question)
        added += 1
        total_in += usage.get("prompt_tokens", 0)
        total_out += usage.get("completion_tokens", 0)
        details = usage.get("completion_tokens_details") or {}
        total_reason += details.get("reasoning_tokens", 0)
        save_items(items)  # 每条都落盘，中途断了不丢
        print(f"  思考链 {len(reasoning)} 字 / 答案 {len(answer)} 字")

    print(f"\n新增 {added} 条，思考链库现有 {len(items)} 条 → {COT_OUT}")
    if total_out:
        effort_price = {"low": 1.0, "high": 1.0, "max": 1.0}[args.effort]
        print(f"token：输入 {total_in} / 输出 {total_out}（其中思考 {total_reason}）")
        print(f"估算花费 ¥{total_in / 1e6 * 1.1 + total_out / 1e6 * 8 * effort_price:.3f}"
              "（按非高峰价，仅供粗算）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
