"""命令行对话窗口：多轮上下文 + 历史 + 斜杠命令。

启动：python chat_window.py
"""

import argparse
from datetime import datetime

try:
    import readline  # noqa: F401  Unix 上支持方向键和行编辑
except ImportError:
    pass  # Windows 用内置控制台编辑

from sinai_nn.chat import (
    CharTokenizer, KnowledgeRetriever, acceptable_generation, load_chat_model,
)
from sinai_nn.chat.config import get_preset, list_presets
from sinai_nn.chat.data import CORPUS, retrieve_chat_reply
from sinai_nn.chat.train import generate
from sinai_nn.utils import set_seed

WIDTH = 70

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


def print_help():
    print(rule())
    print(color("命令", "bold"))
    for cmd, desc in [
        ("/help",     "显示帮助"),
        ("/history",  "显示对话历史"),
        ("/clear",    "清空对话历史"),
        ("/config",   "显示当前模型配置"),
        ("/presets",  "列出所有规模预设（含 72B）"),
        ("/reset",    "重新加载模型"),
        ("/seed N",   "设置随机种子"),
        ("/quit",     "退出"),
    ]:
        print(f"  {color(cmd, 'cyan'):<22} {desc}")
    print(rule())


class Conversation:
    """维护多轮上下文，供生成时拼接。"""

    def __init__(self, max_turns=8):
        self.turns = []
        self.max_turns = int(max_turns)

    def add(self, role, text):
        self.turns.append((role, text, datetime.now().strftime("%H:%M:%S")))
        if len(self.turns) > self.max_turns * 2:
            self.turns = self.turns[-self.max_turns * 2:]

    def context(self, max_chars=120):
        """把最近几轮拼成 prompt 前缀，让模型看到上下文。"""
        recent = self.turns[-4:]
        parts = []
        for role, text, _ in recent:
            prefix = "问" if role == "user" else "答"
            parts.append(f"{prefix}:{text}")
        context = "\n".join(parts)
        return context[-max_chars:]

    def show(self):
        if not self.turns:
            print(color("（还没有对话）", "dim"))
            return
        for role, text, stamp in self.turns:
            who = color("你", "cyan") if role == "user" else color("小AI", "green")
            print(f"[{stamp}] {who}: {text}")

    def clear(self):
        self.turns = []


class ChatWindow:
    def __init__(self, args):
        self.args = args
        self.conversation = Conversation(max_turns=args.context_turns)
        self.seed = args.seed
        self.turn = 0
        self.load_model()

    def load_model(self):
        self.model, self.tokenizer = load_chat_model(self.args.model)
        self.retriever = KnowledgeRetriever()

    def reply(self, query):
        """混合应答：知识库 → 生成 → 语料兜底。"""
        parts = []

        hits = self.retriever.retrieve(query)
        if hits:
            # 有据可查时直接给知识库答案，不再叠加小模型的拼贴生成
            return [("知识库", hits[0][2])]

        # 带上最近上下文作为 prompt
        context = self.conversation.context() if self.args.context else ""
        prompt = f"{context}\n{query}" if context else query

        generated = ""
        for attempt in range(3):
            candidate = generate(
                self.model, self.tokenizer, prompt,
                max_new=self.args.max_new,
                temperature=self.args.temperature + 0.15 * attempt,
                seed=self.seed + self.turn * 3 + attempt,
            ).strip()
            if acceptable_generation(candidate):
                generated = candidate
                break

        if generated:
            parts.append(("生成", generated))
        else:
            fallback = retrieve_chat_reply(query)
            if fallback:
                parts.append(("语料", fallback))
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
            parts = self.reply(query)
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
            print(color("对话历史已清空", "dim"))
        elif cmd == "/config":
            print(rule())
            print(f"模型文件: {self.args.model}")
            print(f"参数量: {sum(p.size for _, p, _ in self.model.parameters()):,}")
            print(f"词表: {self.tokenizer.vocab_size}  温度: {self.args.temperature}  "
                  f"种子: {self.seed}  上下文轮数: {self.args.context_turns}")
            print(rule())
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
              f"{color('[生成]', 'yellow')} 字符级模型  "
              f"{color('[语料]', 'green')} 兜底")
        print(f"  输入 {color('/help', 'cyan')} 查看命令，{color('/quit', 'cyan')} 退出")
        print(color(rule("═"), "cyan"))
        print()


def main():
    parser = argparse.ArgumentParser(description="SinAI 命令行对话窗口")
    parser.add_argument("--model", default="checkpoints/chat.npz")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new", type=int, default=30)
    parser.add_argument("--context-turns", type=int, default=8)
    parser.add_argument("--no-context", action="store_true", help="关闭多轮上下文")
    args = parser.parse_args()
    args.context = not args.no_context
    set_seed(args.seed)
    ChatWindow(args).run()


if __name__ == "__main__":
    main()
