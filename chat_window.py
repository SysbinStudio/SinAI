"""命令行对话窗口：多轮上下文 + 历史 + 斜杠命令。

启动：python chat_window.py
"""

import argparse
import json
import os
import traceback
from datetime import datetime

try:
    import readline  # noqa: F401  Unix 上支持方向键和行编辑
except ImportError:
    pass  # Windows 用内置控制台编辑

from sinai_nn.backend import set_device
from sinai_nn.chat import (
    CharTokenizer, KnowledgeRetriever, acceptable_generation, load_chat_model,
)
from sinai_nn.chat.config import get_preset, list_presets
from sinai_nn.chat.data import (
    CORPUS, chitchat_reply, greeting_reply, is_chitchat, is_latin_heavy,
    retrieve_chat_reply,
)
from sinai_nn.chat.reasoning import (
    classify_question, format_trace, is_reliable_hit, reason, try_calculate,
)
from sinai_nn.chat.engine import (
    ThinkBudget, nodes_to_trace, render as render_thought, think as engine_think,
)
from sinai_nn.chat.cot import build_monologue
from sinai_nn.chat.web import fetch_url
from sinai_nn.chat.train import generate
from sinai_nn.paths import project_path
from sinai_nn.utils import set_seed

WIDTH = 70

# 实时类信息不交给字符级模型或闲聊语料接话，避免「明天天气怎么样」回「是啊适合出去走走」
_REALTIME_HINTS = ("天气", "气温", "预报", "股价", "汇率", "实时",
                   "现在几点", "当前时间", "今天几号")

# 简单 ANSI 配色（Windows 10+ 终端支持）
C = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "cyan": "\033[36m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "red": "\033[31m",
}


def color(text, key):
    return f"{C.get(key, '')}{text}{C['reset']}"


def rule(char="─"):
    return char * WIDTH


def log_error(where, exc):
    """错误写进 data/chat.log，避免窗口一关就找不到现场。"""
    path = project_path("data", "chat.log")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {where}: {type(exc).__name__}: {exc}\n")
            handle.write(traceback.format_exc())
            handle.write("\n")
    except OSError:
        pass  # 日志写不进去也不能把对话弄崩


def load_settings(path=None):
    """读取自动推理开关；坏文件当未开启，不让窗口起不来。"""
    path = path or project_path("data", "chat_settings.json")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return {"auto_reason": bool(data.get("auto_reason", False))}
    except (OSError, ValueError, TypeError):
        return {"auto_reason": False}


def save_settings(auto_reason, path=None):
    path = path or project_path("data", "chat_settings.json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"auto_reason": bool(auto_reason)}, handle,
                      ensure_ascii=False, indent=2)
    except OSError as exc:
        log_error("save_settings", exc)


def print_help():
    print(rule())
    print(color("命令", "bold"))
    for cmd, desc in [
        ("/help",     "显示帮助"),
        ("/history",  "显示对话历史（含压缩摘要）"),
        ("/compact",  "把较早对话压成摘要，腾出上下文"),
        ("/context",  "查看当前实际送进模型的上下文"),
        ("/save",     "把对话历史写到磁盘"),
        ("/load",     "从磁盘恢复对话历史"),
        ("/clear",    "清空对话历史"),
        ("/config",   "显示当前模型配置（含推理引擎）"),
        ("/reason 问题", "思维链 + Web 检索推理（自言自语式思考）"),
        ("/url 链接",   "读取用户给的公开网页（拒绝内网地址）"),
        ("/web on|off", "切换自动推理（设置持久保存）"),
        ("/cot on|off", "切换自言自语/步骤式思考链"),
        ("/engine classic|deep", "切换推理引擎：deep=自适应慢思考（默认），classic=旧线性链"),
        ("/trace",    "查看上一轮推理的思考过程"),
        ("/presets",  "列出所有规模预设（含 72B）"),
        ("/reset",    "重新加载模型"),
        ("/seed N",   "设置随机种子"),
        ("/quit",     "退出"),
    ]:
        print(f"  {color(cmd, 'cyan'):<22} {desc}")
    print(rule())


class Conversation:
    """维护多轮上下文；旧对话压成摘要，而不是直接丢掉。

    字符级模型的 max_seq 通常只有 96，喂太多原文反而会把当前问题挤出去。
    所以这里保留完整历史（可存盘），只把「摘要 + 最近几轮」送进 prompt。
    """

    def __init__(self, max_turns=20, keep_recent=4, summary_chars=160):
        self.turns = []
        self.max_turns = int(max_turns)
        self.keep_recent = int(keep_recent)
        self.summary_chars = int(summary_chars)
        self.summary = ""

    def add(self, role, text):
        self.turns.append((role, text, datetime.now().strftime("%H:%M:%S")))
        if len(self.turns) > self.max_turns * 2:
            self.compact()

    def compact(self):
        """把较早的对话压成一行摘要，返回是否真的压缩了。"""
        cutoff = len(self.turns) - self.keep_recent * 2
        if cutoff <= 0:
            return False
        old = self.turns[:cutoff]
        self.turns = self.turns[cutoff:]
        pieces = []
        for role, text, _ in old:
            prefix = "问" if role == "user" else "答"
            pieces.append(f"{prefix}:{text[:18]}")
        combined = (self.summary + " " + " ".join(pieces)).strip()
        if len(combined) > self.summary_chars:
            combined = combined[-self.summary_chars:]
        self.summary = combined
        return True

    def context(self, max_chars=90):
        """拼出送给模型的上下文：摘要优先，再由新到旧塞最近几轮。"""
        budget = max(20, int(max_chars))
        parts = []
        if self.summary:
            digest = f"摘要:{self.summary}"
            if len(digest) > budget // 2:
                digest = digest[:budget // 2]
            parts.append(digest)
            budget -= len(digest)
        lines = []
        for role, text, _ in reversed(self.turns[-self.keep_recent:]):
            prefix = "问" if role == "user" else "答"
            line = f"{prefix}:{text}"
            if len(line) > budget:
                line = line[-budget:] if budget else ""
            if not line:
                break
            lines.append(line)
            budget -= len(line)
            if budget <= 0:
                break
        lines.reverse()
        return "\n".join(parts + lines)

    def show(self):
        if self.summary:
            print(color(f"[摘要] {self.summary}", "dim"))
        if not self.turns:
            if not self.summary:
                print(color("（还没有对话）", "dim"))
            return
        for role, text, stamp in self.turns:
            who = color("你", "cyan") if role == "user" else color("小AI", "green")
            print(f"[{stamp}] {who}: {text}")

    def clear(self):
        self.turns = []
        self.summary = ""

    def to_dict(self):
        return {"summary": self.summary, "turns": self.turns}

    @classmethod
    def from_dict(cls, data, max_turns=20):
        obj = cls(max_turns=max_turns)
        obj.summary = str((data or {}).get("summary", ""))
        obj.turns = [tuple(item) for item in (data or {}).get("turns", [])
                     if isinstance(item, (list, tuple)) and len(item) == 3]
        return obj


class ChatWindow:
    def __init__(self, args):
        self.args = args
        self.conversation = Conversation(max_turns=args.context_turns)
        self.seed = args.seed
        self.turn = 0
        self.settings_path = project_path("data", "chat_settings.json")
        saved = load_settings(self.settings_path)
        # 命令行显式 --auto-reason 优先；否则沿用 /web 上次保存的选择
        self.auto_reason = (True if getattr(args, "auto_reason", False)
                            else saved["auto_reason"])
        # 思考链默认用自言自语式（DS 风格），/cot off 可切回步骤式
        self.monologue = not getattr(args, "no_monologue", False)
        # 推理引擎：classic 旧版线性链，deep 思考预算引擎（/engine 可切）
        self.engine = str(getattr(args, "engine", "classic")).strip().lower()
        if self.engine not in ("classic", "deep"):
            self.engine = "classic"
        self.max_hypotheses = int(getattr(args, "max_hypotheses", 3))
        self.max_backtracks = int(getattr(args, "max_backtracks", 2))
        self.last_trace = None
        self.last_trace_question = ""
        self.history_path = project_path("data", "chat_history.json")
        if not getattr(args, "no_history", False):
            self.load_history()
        self.load_model()

    def load_history(self):
        if not os.path.exists(self.history_path):
            return
        try:
            with open(self.history_path, encoding="utf-8") as handle:
                self.conversation = Conversation.from_dict(
                    json.load(handle), max_turns=self.args.context_turns)
        except (OSError, ValueError, TypeError) as exc:
            log_error("load_history", exc)

    def save_history(self):
        if getattr(self.args, "no_history", False):
            return
        try:
            os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
            with open(self.history_path, "w", encoding="utf-8") as handle:
                json.dump(self.conversation.to_dict(), handle, ensure_ascii=False, indent=2)
        except OSError as exc:
            log_error("save_history", exc)

    def load_model(self):
        self.model, self.tokenizer = load_chat_model(self.args.model)
        self.retriever = KnowledgeRetriever()

    def show_trace(self, question, trace, title="思考过程："):
        """按当前模式展示推理轨迹：自言自语（默认）或步骤式。"""
        print(color(title, "bold"))
        if getattr(self, "engine", "classic") == "deep" and getattr(self, "deep_nodes", None):
            # deep 引擎自己的结构化节点渲染，比旧链的第一人称模板更贴合
            print(render_thought(self.deep_nodes, "monologue" if self.monologue else "trace"))
        elif self.monologue:
            print(build_monologue(question, trace))
        else:
            print(format_trace(trace))
        print()

    def do_reason(self, question):
        """按当前引擎推理，统一返回 (answer, [(step, detail), ...])。

        deep 引擎的结构化节点另存到 self.deep_nodes，供 show_trace 渲染；
        classic 保持旧链不变。两条路径都设置 last_trace，/trace 可回放。
        """
        ctx = self.conversation.context()
        self.deep_nodes = None
        if self.engine == "deep":
            budget = ThinkBudget(max_hypotheses=self.max_hypotheses,
                                 max_backtracks=self.max_backtracks)
            answer, nodes = engine_think(question, budget=budget, context=ctx)
            self.deep_nodes = nodes
            trace = nodes_to_trace(nodes)
        else:
            answer, trace = reason(question, context=ctx)
        self.last_trace = trace
        self.last_trace_question = question
        return answer, trace

    def reply(self, query):
        """混合应答：算式 → 知识库 → 生成 → 语料兜底。"""
        parts = []

        # 算式直接算，不查知识库也不交给小模型拼答案
        calc_answer, expression, calc_error = try_calculate(query)
        if expression:
            return [("计算", calc_error or f"{expression} = {calc_answer}")]

        if any(k in query for k in _REALTIME_HINTS):
            return [("语料", "这类实时信息我无法可靠获取，建议直接查天气预报等权威渠道，或用 /reason 尝试联网检索。")]

        hits = self.retriever.retrieve(query)
        if hits and is_reliable_hit(query, hits[0][0]):
            # 高相关度命中才直接采用；低分命中交给后面的生成/推理兜底
            return [("知识库", hits[0][2])]

        # 英文寒暄和纯英文输入属于中文字符级模型的分布外，直接走安全回复
        greeting = greeting_reply(query)
        if greeting:
            return [("语料", greeting)]
        chitchat = chitchat_reply(query)
        if chitchat:
            return [("语料", chitchat)]
        if is_latin_heavy(query):
            return [("语料", "我主要用中文对话。试试「你好」，或者问我这个项目本身的问题。")]

        # 开启自动推理后，事实/定义/原因类问题直接走思维链：
        # 小模型常给出「类型的，推荐给我吗？」这类通顺但无意义的接话，
        # 比联网证据更不可信。
        if self.auto_reason and classify_question(query) in ("定义", "事实", "原因", "比较"):
            answer, trace = self.do_reason(query)
            if answer:
                self.last_trace = trace
                self.last_trace_question = query
                return [("推理", answer)]

        # 字符级模型的 max_seq 就是字符数上限，给当前问题留 8 字余量
        budget = max(40, getattr(self.model, "max_seq", 96) - 8)
        context = self.conversation.context(max_chars=budget) if self.args.context else ""
        prompt = f"{context}\n{query}" if context else query

        generated = ""
        for attempt in range(3):
            candidate = generate(
                self.model, self.tokenizer, prompt,
                max_new=self.args.max_new,
                temperature=self.args.temperature + 0.15 * attempt,
                seed=self.seed + self.turn * 3 + attempt,
            ).strip()
            if acceptable_generation(candidate, query=query):
                generated = candidate
                break

        if generated:
            parts.append(("生成", generated))
        else:
            fallback = retrieve_chat_reply(query)
            if fallback:
                parts.append(("语料", fallback))
            elif self.auto_reason:
                # 生成和语料都没接住时，交给思维链 + Web 检索兜底
                answer, trace = self.do_reason(query)
                if answer:
                    parts.append(("推理", answer))
                    self.last_trace = trace
                    self.last_trace_question = query
        return parts

    def run(self):
        self._banner()
        while True:
            try:
                query = input(color("你> ", "bold")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n" + color("再见", "dim"))
                break

            if not query:
                continue
            if query.lower() in ("/quit", "/exit", "quit", "exit", "退出"):
                print(color("再见", "dim"))
                break

            if query.startswith("/"):
                self.handle_command(query)
                continue

            self.turn += 1
            try:
                parts = self.reply(query)
            except Exception as exc:
                log_error("reply", exc)
                print(color("（刚才出错了，详情已写入 data/chat.log）", "red"))
                continue
            self.conversation.add("user", query)

            if not parts:
                reply_text = "（没想好怎么接，换个说法试试）"
                print(f"{color('小AI', 'green')}: {reply_text}")
            else:
                for source, text in parts:
                    tag = color(f"[{source}]", "yellow" if source == "生成" else "blue")
                    print(f"{color('小AI', 'green')} {tag}: {text}")
                    self.conversation.add("assistant", text)
            print()
        self.save_history()

    def handle_command(self, query):
        cmd, _, arg = query.partition(" ")
        cmd = cmd.lower()
        if cmd == "/help":
            print_help()
        elif cmd == "/history":
            print(rule())
            self.conversation.show()
            print(rule())
        elif cmd == "/clear":
            self.conversation.clear()
            self.save_history()
            print(color("对话历史已清空", "dim"))
        elif cmd == "/compact":
            if self.conversation.compact():
                self.save_history()
                print(color(f"已压缩，摘要：{self.conversation.summary}", "dim"))
            else:
                print(color("对话太短，没什么可压缩的", "dim"))
        elif cmd == "/context":
            text = self.conversation.context(max_chars=160)
            print(rule())
            print(color(f"摘要 {len(self.conversation.summary)} 字 / 历史 "
                        f"{len(self.conversation.turns)} 条", "dim"))
            print(text or color("（空）", "dim"))
            print(rule())
        elif cmd == "/save":
            self.save_history()
            print(color(f"对话已保存到 {self.history_path}", "dim"))
        elif cmd == "/load":
            self.load_history()
            print(color(f"已从 {self.history_path} 恢复", "dim"))
        elif cmd == "/config":
            print(rule())
            print(f"模型文件: {self.args.model}")
            print(f"参数量: {sum(p.size for _, p, _ in self.model.parameters()):,}")
            print(f"词表: {self.tokenizer.vocab_size}  温度: {self.args.temperature}  "
                  f"种子: {self.seed}  上下文轮数: {self.args.context_turns}")
            print(f"自动推理: {'开启' if self.auto_reason else '关闭'}（/web on|off 可改，持久保存）")
            print(f"思考链样式: {'自言自语' if self.monologue else '步骤式'}（/cot on|off 可改）")
            engine = getattr(self, "engine", "classic")
            print(f"推理引擎: {engine}（/engine classic|deep 可改）"
                  + (f"，假设 {self.max_hypotheses} / 回溯 {self.max_backtracks}"
                     if engine == "deep" else ""))
            print(rule())
        elif cmd == "/reason":
            question = arg.strip()
            if not question:
                print(color("用法: /reason 问题，例如 /reason Python 是什么", "red"))
                return
            if is_chitchat(question):
                print(color("（闲聊不是可检索的问题，转为普通对话）", "dim"))
                parts = self.reply(question)
                if any(source == "生成" for source, _ in parts):
                    parts = [("语料", "我只会按证据回答问题，换个具体的问题试试吧")]
                self.conversation.add("user", question)
                if not parts:
                    parts = [("语料", "（没想好怎么接，换个说法试试）")]
                for source, text in parts:
                    tag = color(f"[{source}]", "yellow" if source == "生成" else "blue")
                    print(f"{color('小AI', 'green')} {tag}: {text}")
                    self.conversation.add("assistant", text)
                print()
                return
            answer, trace = self.do_reason(question)
            self.show_trace(question, trace)
            tag = color("[推理]", "yellow")
            print(f"{color('小AI', 'green')} {tag}: {answer or '（没有找到可靠证据，试试换个问法）'}")
            self.conversation.add("user", question)
            if answer:
                self.conversation.add("assistant", answer)
        elif cmd == "/url":
            target = arg.strip()
            if not target:
                print(color("用法: /url https://example.com/article", "red"))
                return
            try:
                page = fetch_url(target)
            except ValueError as exc:
                print(color(f"已拒绝：{exc}", "red"))
                return
            except Exception as exc:
                log_error("url", exc)
                print(color("读取失败，详情已写入 data/chat.log", "red"))
                return
            print(color(f"标题：{page['title'] or '（无标题）'}", "bold"))
            print(page["text"][:800] or "（页面没有可提取的文本）")
            self.conversation.add("user", target)
            self.conversation.add("assistant", page["text"][:200])
        elif cmd == "/web":
            mode = arg.strip().lower()
            if mode in ("on", "off"):
                self.auto_reason = mode == "on"
                save_settings(self.auto_reason, self.settings_path)
                print(color(f"自动联网推理已{'开启' if self.auto_reason else '关闭'}（下次启动仍生效）", "dim"))
            else:
                print(color("用法: /web on  或  /web off", "red"))
        elif cmd == "/trace":
            trace = getattr(self, "last_trace", None)
            if trace:
                self.show_trace(getattr(self, "last_trace_question", ""), trace)
            else:
                print(color("（本轮没有推理轨迹）", "dim"))
        elif cmd == "/cot":
            mode = arg.strip().lower()
            if mode in ("on", "off"):
                self.monologue = mode == "on"
                print(color(f"自言自语思考链已{'开启' if self.monologue else '关闭'}"
                            "（关掉后用步骤式轨迹）", "dim"))
            else:
                print(color(f"当前：{'自言自语' if self.monologue else '步骤式'}；"
                            "用法: /cot on  或  /cot off", "dim"))
        elif cmd == "/engine":
            mode = arg.strip().lower()
            if mode in ("classic", "deep"):
                self.engine = mode
                self.deep_nodes = None
                print(color(f"推理引擎已切到 {mode}"
                            + ("：思考预算/多假设/验证/回溯" if mode == "deep" else "：旧版线性链"), "dim"))
            else:
                print(color(f"当前引擎: {getattr(self, 'engine', 'classic')}；"
                            "用法: /engine classic  或  /engine deep", "dim"))
        elif cmd == "/presets":
            list_presets()
        elif cmd == "/reset":
            self.load_model()
            self.conversation.clear()
            print(color("模型已重新加载，历史已清空", "dim"))
        elif cmd == "/seed":
            try:
                self.seed = int(arg.strip())
                print(color(f"随机种子设为 {self.seed}", "dim"))
            except ValueError:
                print(color("用法: /seed 42", "red"))
        else:
            print(color(f"未知命令 {cmd}，输入 /help 查看帮助", "red"))

    def _banner(self):
        print()
        print(color(rule("═"), "cyan"))
        title = "  SinAI 对话窗口  ·  纯 NumPy 手写 Transformer"
        print(color(title, "bold"))
        print(color(rule("═"), "cyan"))
        print(f"  模型: {color(self.args.model, 'yellow')}")
        print(f"  参数: {sum(p.size for _, p, _ in self.model.parameters()):,}")
        print(f"  回复标注: {color('[知识库]', 'blue')} 有依据  "
              f"{color('[计算]', 'blue')} 算式直算  "
              f"{color('[生成]', 'yellow')} 字符级模型  "
              f"{color('[语料]', 'green')} 兜底  "
              f"{color('[推理]', 'yellow')} 思维链+Web")
        print(f"  输入 {color('/help', 'cyan')} 查看命令，{color('/quit', 'cyan')} 退出")
        print(color(rule("═"), "cyan"))
        print()


def main():
    parser = argparse.ArgumentParser(description="SinAI 命令行对话窗口")
    parser.add_argument("--model", default=project_path("checkpoints", "chat.npz"))
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new", type=int, default=30)
    parser.add_argument("--context-turns", type=int, default=20,
                        help="保留多少轮完整历史，超出的自动压成摘要（默认 20）")
    parser.add_argument("--no-context", action="store_true", help="关闭多轮上下文")
    parser.add_argument("--no-history", action="store_true",
                        help="不读写 data/chat_history.json，本次对话不留痕")
    parser.add_argument("--auto-reason", action="store_true",
                        help="知识库和语料都没接住时自动尝试联网推理")
    parser.add_argument("--no-monologue", action="store_true",
                        help="思考链用步骤式而非自言自语式（默认自言自语）")
    parser.add_argument("--engine", choices=["classic", "deep"], default="deep",
                        help="推理引擎：deep 自适应慢思考（默认），classic 旧线性链（窗口内 /engine 可切）")
    parser.add_argument("--max-hypotheses", type=int, default=3,
                        help="deep 引擎最多尝试几条假设（默认 3）")
    parser.add_argument("--max-backtracks", type=int, default=2,
                        help="deep 引擎最多回溯几次（默认 2）")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                        help="计算设备；gpu 需装 CuPy（默认 cpu）")
    args = parser.parse_args()
    args.context = not args.no_context
    if args.device == "gpu":
        try:
            set_device("gpu")
        except RuntimeError as exc:
            print(f"错误：{exc}")
            sys.exit(2)
    set_seed(args.seed)
    ChatWindow(args).run()


if __name__ == "__main__":
    main()
