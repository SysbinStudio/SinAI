"""SinAI HTTP API：把对话能力暴露给外部程序。

只依赖标准库 + NumPy，复用 chat.py 的 build_answer 和 reasoning.reason。
模型在启动时加载一次，所有请求共享，不重复读 100MB 权重。

启动：
    python api_server.py --model checkpoints/chat_balanced.npz
    python api_server.py --no-web                       # /api/reason 默认只查离线知识库
    python api_server.py --host 0.0.0.0 --port 8000 --token 你的密钥 --cors-origin '*'

端点（开放平台控制台）：
    GET  /console             DeepSeek 风格控制台（登录 / 用量 / Key / 账单 / 文档）
    POST /api/register        注册：{"username": "...", "password": "..."}
    POST /api/login           登录：{"username": "...", "password": "..."} → 会话 token
    POST /api/logout          登出（需会话 token）
    GET  /api/me              当前登录账号（需会话 token）
    GET  /health              健康检查
    GET  /                    接口说明

端点（Key 与用量，需登录会话或主 token）：
    POST /api/newkey          创建 Key：{"name": "...", "note": "..."}
    GET  /api/keys            列出自己的 Key（管理员看全部）
    POST /api/revoke          撤销 Key：{"name": "..."}
    GET  /api/usage           Token 用量统计与明细（管理员看全部）

端点（问答）：
    POST /api/ask             混合应答：算式 → 知识库 → 生成
    POST /api/reason          思维链推理（可带 Web 检索）
    OPTIONS *                 CORS 预检

账号用用户名 + 密码（PBKDF2 加盐哈希，存 data/api_users.json，gitignore），
首个注册用户为管理员；会话 token（sess- 前缀）与 Key（sk-sinai- 前缀）
分开，Key 明文只在创建时返回一次、只存哈希。每次问答按归属账号记录
token 消耗到 data/api_usage.json。公网部署请置于 HTTPS 网关之后。

端点（OpenAI 兼容，供 SDK / Cursor / LangChain 直接接入）：
    GET  /v1/models             模型列表（sinai-chat / sinai-reason）
    POST /v1/chat/completions   标准 chat 请求，支持 stream=true 的 SSE 流式

OpenAI 端点是协议适配层：messages 取最后一条 user 内容当问题；
模型名不变，但行为分两级：sinai-chat 走推理链、sinai-reason 走深度引擎
（取消旧的"常规"快速问答档）；usage 的 token 数按字符级模型的
字符数计（本项目 token 就是单个字符）。流式是整段答案生成后分块下发，
不是逐 token 实时生成。

安全默认值：只监听 127.0.0.1、无 token 时仅本机可用、请求体 ≤64KB、
问题 ≤2000 字、推理线程串行化避免共享 RNG 竞争。要对外网开放必须显式
指定 --host 0.0.0.0，强烈建议同时设置 --token。
"""

import argparse
import hmac
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chat import build_answer
from sinai_nn.backend import device_name, set_device
from sinai_nn.chat import KNOWLEDGE, KnowledgeRetriever, load_chat_model
from sinai_nn.chat.reasoning import reason
from sinai_nn.paths import project_path

DEFAULT_MODEL = project_path("checkpoints", "chat_balanced.npz")


class _NullLock:
    """无锁上下文：给没有 self.lock 的测试替身用。"""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
MAX_BODY = 64 * 1024
MAX_QUESTION = 2000
TOKEN_ENV = "SINAI_API_TOKEN"
TOKEN_HEADER = "Authorization"


class ApiEngine:
    """持有模型与检索器，把 CLI 的应答逻辑包成可注入的服务对象。"""

    def __init__(self, model, tokenizer, retriever, model_path, web_default=True):
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.model_path = model_path
        self.web_default = web_default
        self.lock = threading.Lock()

    def health(self):
        return {
            "status": "ok",
            "model": os.path.basename(self.model_path),
            "device": device_name(),
            "vocab_size": self.tokenizer.vocab_size,
            "knowledge_entries": len(KNOWLEDGE),
        }

    def ask(self, question, temperature=0.8, seed=42, max_new=30, instruction=None):
        with self.lock:
            parts = build_answer(question, self.model, self.tokenizer,
                                 self.retriever, temperature=temperature,
                                 seed=seed, max_new=max_new, instruction=instruction)
        return _format_ask(question, parts)

    def reason(self, question, use_web=None, instruction=None):
        if use_web is None:
            use_web = self.web_default
        with self.lock:
            answer, trace = reason(question, use_web=use_web, instruction=instruction)
        return {
            "question": question,
            "answer": answer,
            "trace": [{"step": step, "detail": detail} for step, detail in trace],
        }

    def deep_reason(self, question, use_web=None, instruction=None, budget=None,
                    max_hypotheses=None, max_backtracks=None):
        """走 mini 推理引擎：思考预算 → 多假设 → 验证 → 回溯 → 综合。

        返回结构与 ``reason()`` 兼容（多出结构化节点字段），便于前端平滑切换。
        """
        from sinai_nn.chat.engine import ThinkBudget, think as engine_think

        if use_web is None:
            use_web = self.web_default
        if budget is None:
            budget = ThinkBudget(
                max_hypotheses=max_hypotheses or 3,
                max_backtracks=max_backtracks or 2,
                use_web=bool(use_web),
            )
        # 测试替身可能没有 lock；有锁就串行保护模型，没有就直接跑
        lock = getattr(self, "lock", None)
        with lock if lock is not None else _NullLock():
            answer, nodes = engine_think(question, budget, instruction=instruction,
                                         use_web=use_web)
        return {
            "question": question,
            "answer": answer,
            # 旧式字段：兼容现有前端 / trace 渲染
            "trace": [{"step": node.stage, "detail": node.detail} for node in nodes],
            # 新字段：结构化思维节点，含置信度与元数据
            "nodes": [node.as_dict() for node in nodes],
        }

    def models(self):
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": "sinai-chat", "object": "model", "created": now,
                 "owned_by": "sinai"},
                {"id": "sinai-reason", "object": "model", "created": now,
                 "owned_by": "sinai"},
            ],
        }

    def chat_completion(self, question, model="sinai-chat", temperature=0.8,
                        seed=42, max_tokens=30, use_web=None, instruction=None,
                        think_aloud=False):
        """构造 OpenAI chat.completion 响应体。

        ``think_aloud`` 为真时，像 DeepSeek reasoner 那样把自言自语思考链
        放进 ``message.reasoning_content``，最终答案仍在 ``content``。
        """
        from sinai_nn.chat.engine import render as render_thought
        from sinai_nn.chat.prompt import parse_instruction

        parsed = parse_instruction(instruction) if instruction else {}
        # 模型 ID 不变，但行为分两级——"常规"快速问答档已取消：
        #   sinai-chat   → 推理链 reason()（原 sinai-reason 的路径）
        #   sinai-reason → 深度引擎 deep_reason()（原 think_aloud + deep 的路径）
        # system 里写 think 或请求 think_aloud，同样强制走深度引擎。
        want_deep = (("reason" in (model or "").lower())
                     or think_aloud or parsed.get("think_aloud"))
        reasoning_content = None
        # 只有真实引擎（有 model 属性）才有 deep_reason 能力；
        # 测试替身没有 model，降级走可重写的 reason()，保持向后兼容。
        use_deep = (want_deep
                    and hasattr(self, "model") and hasattr(self, "deep_reason"))
        if use_deep:
            result = self.deep_reason(question, use_web=use_web,
                                      instruction=instruction)
            from sinai_nn.chat.engine import ThinkNode
            nodes = [ThinkNode(item["stage"], item["detail"],
                               item.get("confidence", 0.0), item.get("meta", {}))
                     for item in result["nodes"]]
            reasoning_content = render_thought(nodes, "monologue")
        else:
            # sinai-chat 及测试替身：统一走推理链，不再走常规快速问答 ask()
            result = self.reason(question, use_web=use_web, instruction=instruction)
            if think_aloud or parsed.get("think_aloud"):
                # 没有 deep 能力时，旧链也渲染成第一人称独白
                from sinai_nn.chat.cot import build_monologue
                pairs = [(item["step"], item["detail"]) for item in result["trace"]]
                reasoning_content = build_monologue(question, pairs)
        answer = result["answer"] or "（没有找到可靠证据）"
        prompt_tokens = len(question) + len(instruction or "")
        completion_tokens = len(answer) + len(reasoning_content or "")
        message = {"role": "assistant", "content": answer}
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:12],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model or "sinai-chat",
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }


def _format_ask(question, parts):
    return {
        "question": question,
        "parts": [{"source": source, "text": text} for source, text in parts],
        "answer": "\n".join(f"[{source}] {text}" for source, text in parts),
    }


def make_handler(engine, token="", cors_origin="", key_store=None,
                 user_store=None, usage_store=None):
    """构造请求处理器类；依赖通过闭包注入，便于测试。"""
    expected_token = (token or "").strip()
    allow_origin = (cors_origin or "").strip()
    keys = key_store
    users = user_store
    usage = usage_store

    class ApiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "SinAI-API/1.0"

        def log_message(self, fmt, *args):
            # 精简访问日志，避免刷屏但仍可追溯
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        # ---------- 响应工具 ----------
        def _send(self, status, payload, extra_headers=None):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if allow_origin:
                self.send_header("Access-Control-Allow-Origin", allow_origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers",
                                 "Content-Type, " + TOKEN_HEADER)
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status, code, message):
            self._send(status, {"error": {"code": code, "message": message}})

        def _supplied_token(self):
            supplied = self.headers.get(TOKEN_HEADER, "")
            prefix = "Bearer "
            if supplied.startswith(prefix):
                supplied = supplied[len(prefix):]
            return supplied.strip()

        def _session_user(self):
            """从 Bearer token 解析登录会话，返回 (username, is_admin) 或 (None, False)。"""
            if users is None:
                return None, False
            token = self._supplied_token()
            username = users.username_for_session(token)
            if not username:
                return None, False
            return username, users.is_admin(username)

        def _authorized(self):
            """问答端点：主 token、登录会话、或任意有效用户 Key 都能调用。"""
            if not expected_token and keys is None and users is None:
                return True
            supplied = self._supplied_token()
            if expected_token and hmac.compare_digest(supplied, expected_token):
                return True
            username, _ = self._session_user()
            if username:
                return True
            if keys is not None and keys.is_valid(supplied):
                return True
            # 既没设主 token、又没有账号/Key 体系时，行为同旧的「无鉴权」
            return not expected_token

        def _is_admin(self):
            """管理端点：主 token 或管理员账号通过；普通用户/Key 不行。"""
            if not expected_token and users is None:
                return True  # 本机无任何凭证体系时默认放开
            if expected_token and hmac.compare_digest(self._supplied_token(), expected_token):
                return True
            _, is_admin = self._session_user()
            return is_admin

        def _human_identity(self):
            """管理端点身份：主 token 或登录会话；纯 API Key 一律拒绝。

            返回 (username, is_admin)；无凭证体系时返回 ("local", True) 保持
            本机旧行为；无法识别返回 (None, False)。
            """
            supplied = self._supplied_token()
            if expected_token and hmac.compare_digest(supplied, expected_token):
                return "master", True
            username, is_admin = self._session_user()
            if username:
                return username, is_admin
            if not expected_token and users is None:
                return "local", True  # 无任何凭证体系：本机默认放开
            return None, False

        def _caller_owner(self):
            """本次调用的归属账号，用于用量和 Key 归属。

            优先级：会话用户 > Key 的 owner > 主 token(master) > anonymous。
            """
            username, _ = self._session_user()
            if username:
                return username
            supplied = self._supplied_token()
            if expected_token and hmac.compare_digest(supplied, expected_token):
                return "master"
            if keys is not None and supplied:
                owner = keys.owner_of(supplied)
                if owner is not None:
                    return owner or "master"
            return "anonymous"

        def _record_usage(self, endpoint, prompt_tokens=0, completion_tokens=0,
                          model="sinai-chat"):
            if usage is None:
                return
            usage.record(self._caller_owner(), endpoint, prompt_tokens,
                         completion_tokens, model)

        def _client_ip(self):
            return self.client_address[0] if self.client_address else "unknown"

        def _read_json(self):
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise _BadRequest("缺少 Content-Length")
            try:
                length = int(raw_len)
            except ValueError:
                raise _BadRequest("Content-Length 不是整数")
            if length <= 0:
                raise _BadRequest("请求体为空")
            if length > MAX_BODY:
                raise _TooLarge(f"请求体超过 {MAX_BODY} 字节")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise _BadRequest("请求体不是合法 UTF-8 JSON")
            if not isinstance(data, dict):
                raise _BadRequest("请求体必须是 JSON 对象")
            return data

        # ---------- 路由 ----------
        def do_OPTIONS(self):
            self._send_no_body(204)

        def _send_no_body(self, status):
            self.send_response(status)
            self.send_header("Content-Length", "0")
            if allow_origin:
                self.send_header("Access-Control-Allow-Origin", allow_origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers",
                                 "Content-Type, " + TOKEN_HEADER)
            self.end_headers()

        def _send_stream(self, frames):
            """SSE 流式响应：逐帧写出后关闭连接，让客户端读到 EOF。"""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            if allow_origin:
                self.send_header("Access-Control-Allow-Origin", allow_origin)
                self.send_header("Vary", "Origin")
            self.end_headers()
            for frame in frames:
                self.wfile.write(frame)
                self.wfile.flush()
            self.close_connection = True

        def _send_html(self, content):
            body = content.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if allow_origin:
                self.send_header("Access-Control-Allow-Origin", allow_origin)
            self.end_headers()
            self.wfile.write(body)

        def _send_vendor(self, name):
            """Serve 白名单内的前端静态库（marked / DOMPurify），供文档页渲染 md。"""
            content = _load_vendor(name)
            if content is None:
                return self._error(404, "not_found", "静态资源不存在")
            body = content.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/console", "/console/"):
                return self._send_html(_load_console_page())
            if path in ("/vendor/marked.min.js", "/vendor/purify.min.js"):
                return self._send_vendor(path.rsplit("/", 1)[-1])
            if not self._authorized():
                return self._error(401, "unauthorized", "缺少或错误的 API token")
            if path == "/health":
                return self._send(200, engine.health())
            if path == "/v1/models":
                return self._send(200, engine.models())
            if path == "/api/me":
                username, is_admin = self._session_user()
                if username:
                    return self._send(200, {"logged_in": True,
                                            "username": username, "is_admin": is_admin})
                if expected_token and hmac.compare_digest(self._supplied_token(), expected_token):
                    return self._send(200, {"logged_in": True,
                                            "username": "master", "is_admin": True,
                                            "by": "token"})
                return self._send(200, {"logged_in": False})

            if path == "/api/keys":
                username, is_admin = self._human_identity()
                if not username:
                    return self._error(401 if not self._supplied_token() else 403,
                                       "unauthorized", "请先登录（API Key 不能管理账号）")
                if keys is None:
                    return self._error(404, "not_found", "未启用 Key 管理")
                owner = None if is_admin else username
                return self._send(200, {"count": keys.count_active(owner),
                                        "keys": keys.list_keys(owner)})

            if path == "/api/usage":
                username, is_admin = self._human_identity()
                if not username:
                    return self._error(401 if not self._supplied_token() else 403,
                                       "unauthorized", "请先登录（API Key 不能查看用量）")
                if usage is None:
                    return self._error(404, "not_found", "未启用用量统计")
                owner = None if is_admin else username
                return self._send(200, usage.summary(owner))
            if path == "/":
                return self._send(200, {
                    "name": "SinAI API",
                    "console": "GET /console  打开 Key 管理网页",
                    "endpoints": {
                        "GET /health": "健康检查",
                        "GET /console": "Key 管理网页（DeepSeek 风格）",
                        "POST /api/newkey": '{"name": "我的应用", "note": "可选备注"}  自助创建 Key（无需鉴权）',
                        "GET /api/keys": "列出 Key（脱敏，需主 token）",
                        "POST /api/revoke": '{"name": "..."}  撤销 Key（需主 token）',
                        "POST /api/ask": '{"question": "...", "temperature": 0.8, "max_new": 30, "seed": 42}',
                        "POST /api/reason": '{"question": "...", "use_web": true, "engine": "deep", "max_hypotheses": 3, "max_backtracks": 2}  engine=deep 走思考预算引擎，classic 走旧版线性链',
                        "GET /v1/models": "OpenAI 兼容：模型列表",
                        "POST /v1/chat/completions": "OpenAI 兼容：chat 请求（支持 stream）",
                    },
                })
            return self._error(404, "not_found", "未知路径")

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")

            # 注册 / 登录 / 登出：无需鉴权（要先能拿到会话）
            if path in ("/api/register", "/api/login", "/api/logout"):
                if users is None:
                    return self._error(404, "not_found", "未启用账号系统")
                if path == "/api/logout":
                    token = self._supplied_token()
                    users.logout(token)
                    return self._send(200, {"logged_out": True})
                try:
                    data = self._read_json()
                    username = data.get("username")
                    password = data.get("password")
                    if not isinstance(username, str) or not isinstance(password, str):
                        raise _BadRequest("username 和 password 必须是字符串")
                    if path == "/api/register":
                        session, info = users.register(username, password)
                    else:
                        session, info = users.login(username, password)
                        if session is None:
                            return self._error(401, "unauthorized", "用户名或密码错误")
                    return self._send(200, {"token": session, "user": info})
                except ValueError as exc:
                    return self._error(400, "bad_request", str(exc))
                except _BadRequest as exc:
                    return self._error(400, "bad_request", str(exc))
                except _TooLarge as exc:
                    return self._error(413, "payload_too_large", str(exc))

            # 创建 Key：需登录或主 token（纯 API Key 不可创建），Key 归属当前账号
            if path == "/api/newkey":
                caller, _ = self._human_identity()
                if not caller:
                    return self._error(401 if not self._supplied_token() else 403,
                                       "unauthorized", "请先登录（API Key 不能创建 Key）")
                if keys is None:
                    return self._error(404, "not_found", "未启用 Key 管理")
                try:
                    data = self._read_json()
                    name = data.get("name")
                    note = data.get("note", "")
                    if not isinstance(name, str):
                        raise _BadRequest("name 必须是字符串")
                    if not isinstance(note, str):
                        raise _BadRequest("note 必须是字符串")
                    plain, record = keys.create(name, ip=self._client_ip(),
                                                note=note, owner=caller)
                    # 只回客户端该看的字段：哈希/来源 IP 属于内部数据
                    result = {k: record[k] for k in
                              ("name", "masked", "created", "note")}
                    result["key"] = plain
                    result["message"] = "请立即保存，完整 Key 只显示这一次"
                    return self._send(200, result)
                except ValueError as exc:
                    return self._error(400, "bad_request", str(exc))
                except PermissionError as exc:
                    return self._error(429, "rate_limited", str(exc))
                except _BadRequest as exc:
                    return self._error(400, "bad_request", str(exc))
                except _TooLarge as exc:
                    return self._error(413, "payload_too_large", str(exc))

            # 撤销 Key：本人或管理员（纯 API Key 不可撤销）
            if path == "/api/revoke":
                username, is_admin = self._human_identity()
                if not username:
                    return self._error(401 if not self._supplied_token() else 403,
                                       "unauthorized", "请先登录（API Key 不能撤销 Key）")
                if keys is None:
                    return self._error(404, "not_found", "未启用 Key 管理")
                try:
                    data = self._read_json()
                    name = data.get("name")
                    if not isinstance(name, str) or not name.strip():
                        raise _BadRequest("name 必须是非空字符串")
                    owner = None if is_admin else username
                    if not keys.revoke(name, owner=owner):
                        return self._error(404, "not_found", "没有该名称的有效 Key")
                    return self._send(200, {"name": name.strip(), "revoked": True})
                except _BadRequest as exc:
                    return self._error(400, "bad_request", str(exc))

            if not self._authorized():
                return self._error(401, "unauthorized", "缺少或错误的 API token")
            allowed = ("/api/ask", "/api/reason", "/v1/chat/completions", "/v1")
            if path not in allowed:
                return self._error(404, "not_found", "未知路径")
            try:
                data = self._read_json()
                if path in ("/v1/chat/completions", "/v1"):
                    # /v1 作为 /v1/chat/completions 的别名：部分客户端把 base_url
                    # 配成 .../v1 后直接 POST，不带 /chat/completions 后缀
                    question, instruction = _parse_messages(data)
                    model = data.get("model", "sinai-chat")
                    if not isinstance(model, str) or not model.strip():
                        raise _BadRequest("model 必须是非空字符串")
                    # OpenAI 默认 temperature=1、max_tokens=4096；本项目上限更小，收敛到合法区间
                    temperature = min(_openai_number(data, "temperature", 1.0, 0.0, 2.0), 2.0)
                    max_tokens = min(_integer(data, "max_tokens", 200, 1, 100000), 200)
                    seed = _integer(data, "seed", 42, 0, 2 ** 31 - 1)
                    use_web = _boolean(data, "use_web",
                                       getattr(engine, "web_default", True))
                    think_aloud = _boolean(data, "think_aloud", False)
                    response = engine.chat_completion(
                        question, model=model.strip(),
                        temperature=max(0.1, temperature), seed=seed,
                        max_tokens=max_tokens, use_web=use_web,
                        instruction=instruction, think_aloud=think_aloud)
                    u = response["usage"]
                    self._record_usage("/v1/chat/completions", u["prompt_tokens"],
                                       u["completion_tokens"], model.strip())
                    if _boolean(data, "stream", False):
                        return self._send_stream(_stream_chunks(response))
                    return self._send(200, response)

                question = _require_question(data)
                instruction = data.get("instruction", "")
                if not isinstance(instruction, str):
                    raise _BadRequest("instruction 必须是字符串")
                if path == "/api/ask":
                    temperature = _number(data, "temperature", 0.8, 0.1, 2.0)
                    max_new = _integer(data, "max_new", 30, 1, 200)
                    seed = _integer(data, "seed", 42, 0, 2 ** 31 - 1)
                    result = engine.ask(question, temperature=temperature,
                                        seed=seed, max_new=max_new,
                                        instruction=instruction)
                    self._record_usage("/api/ask", len(question) + len(instruction),
                                       len(result.get("answer", "")), "sinai-chat")
                else:
                    use_web = _boolean(data, "use_web",
                                       getattr(engine, "web_default", True))
                    engine_kind = str(data.get("engine", "classic")).strip().lower()
                    if engine_kind not in ("deep", "classic"):
                        raise _BadRequest("engine 只能是 deep 或 classic")
                    if (engine_kind == "deep" and hasattr(engine, "model")
                            and hasattr(engine, "deep_reason")):
                        max_hypotheses = _integer(data, "max_hypotheses", 3, 1, 8)
                        max_backtracks = _integer(data, "max_backtracks", 2, 0, 8)
                        result = engine.deep_reason(
                            question, use_web=use_web, instruction=instruction,
                            max_hypotheses=max_hypotheses, max_backtracks=max_backtracks)
                    else:
                        result = engine.reason(question, use_web=use_web,
                                               instruction=instruction)
                    self._record_usage("/api/reason", len(question) + len(instruction),
                                       len(result.get("answer", "")), "sinai-reason")
                return self._send(200, result)
            except _BadRequest as exc:
                return self._error(400, "bad_request", str(exc))
            except _TooLarge as exc:
                return self._error(413, "payload_too_large", str(exc))
            except Exception as exc:  # 不把堆栈泄露给客户端
                traceback.print_exc()
                return self._error(500, "internal_error",
                                   f"{type(exc).__name__}: {exc}")

    return ApiHandler


class _BadRequest(ValueError):
    pass


class _TooLarge(ValueError):
    pass


def _load_console_page():
    """读取 Key 管理网页；缺文件时给一个简短提示页，不让服务崩。"""
    page = project_path("web", "console.html")
    try:
        with open(page, "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ("<!doctype html><meta charset='utf-8'><title>SinAI</title>"
                "<h2>控制台页面缺失</h2><p>请确认 web/console.html 存在。</p>")


_VENDOR_ALLOW = {"marked.min.js", "purify.min.js"}


def _load_vendor(name):
    """只允许读取 web/vendor 下的白名单静态库，防路径穿越。"""
    if name not in _VENDOR_ALLOW:
        return None
    try:
        with open(project_path("web", "vendor", name), "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return None


def _require_question(data):
    value = data.get("question")
    if not isinstance(value, str) or not value.strip():
        raise _BadRequest("question 必须是非空字符串")
    value = value.strip()
    if len(value) > MAX_QUESTION:
        raise _BadRequest(f"question 超过 {MAX_QUESTION} 字")
    return value


def _number(data, key, default, low, high):
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _BadRequest(f"{key} 必须是数字")
    if not low <= value <= high:
        raise _BadRequest(f"{key} 需在 {low} 到 {high} 之间")
    return float(value)


def _integer(data, key, default, low, high):
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _BadRequest(f"{key} 必须是整数")
    if not low <= value <= high:
        raise _BadRequest(f"{key} 需在 {low} 到 {high} 之间")
    return value


def _boolean(data, key, default):
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise _BadRequest(f"{key} 必须是 true 或 false")
    return value


def _parse_messages(data):
    """解析 OpenAI messages，返回 ``(question, instruction)``。

    - question：最后一条 user 内容；
    - instruction：所有 system 内容拼起来（提示词注入入口）。
    """
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _BadRequest("messages 必须是非空数组")
    question = None
    system_parts = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role == "user" and isinstance(content, str):
            question = content.strip()
        elif role == "system" and isinstance(content, str) and content.strip():
            system_parts.append(content.strip())
    if not question:
        raise _BadRequest("messages 里缺少非空的 user 内容")
    if len(question) > MAX_QUESTION:
        raise _BadRequest(f"问题超过 {MAX_QUESTION} 字")
    instruction = "\n".join(system_parts)[:MAX_QUESTION]
    return question, instruction


def _extract_messages(data):
    """兼容旧调用：只取 question。新代码请用 _parse_messages。"""
    return _parse_messages(data)[0]


def _openai_number(data, key, default, low, high):
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _BadRequest(f"{key} 必须是数字")
    if not low <= value <= high:
        raise _BadRequest(f"{key} 需在 {low} 到 {high} 之间")
    return float(value)


def _sse_frame(payload):
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")


def _stream_chunks(response, chunk_size=8):
    """把完整回答切成增量帧：先发 role，再按字符分块，最后 finish_reason。"""
    base = {key: response[key] for key in ("id", "created", "model")}
    first = dict(base, object="chat.completion.chunk",
                 choices=[{"index": 0, "delta": {"role": "assistant", "content": ""},
                           "finish_reason": None}])
    yield _sse_frame(first)
    content = response["choices"][0]["message"]["content"]
    for start in range(0, len(content), chunk_size):
        piece = content[start:start + chunk_size]
        frame = dict(base, object="chat.completion.chunk",
                     choices=[{"index": 0, "delta": {"content": piece},
                               "finish_reason": None}])
        yield _sse_frame(frame)
    last = dict(base, object="chat.completion.chunk",
                choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
    yield _sse_frame(last)
    yield b"data: [DONE]\n\n"


def build_engine(model_path, device="cpu", web_default=True):
    if device == "gpu":
        set_device("gpu")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在：{model_path}；先用 chat.py train 训练")
    model, tokenizer = load_chat_model(model_path)
    return ApiEngine(model, tokenizer, KnowledgeRetriever(), model_path,
                     web_default=web_default)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SinAI HTTP API 服务")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="对话模型 .npz 路径")
    parser.add_argument("--host", default="127.0.0.1",
                        help="监听地址；对外网开放用 0.0.0.0（建议配合 --token）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--token", default=os.environ.get(TOKEN_ENV, ""),
                        help=f"API token；也可设环境变量 {TOKEN_ENV}。留空则无鉴权")
    parser.add_argument("--cors-origin", default="",
                        help="CORS 允许来源，如 '*' 或 'https://example.com'；默认关闭")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                        help="计算设备；gpu 需装 CuPy")
    parser.add_argument("--no-web", action="store_true",
                        help="/api/reason 默认不联网，只用离线知识库（请求可用 use_web=true 覆盖）")
    args = parser.parse_args(argv)

    if not 1 <= args.port <= 65535:
        parser.error("--port 需在 1 到 65535 之间")
    public = args.host not in ("127.0.0.1", "localhost", "::1")
    if public and not args.token.strip():
        print("警告：监听非本机地址且未设置 token，任何人都能调用本服务。",
              file=sys.stderr)
        print(f"      建议设置环境变量 {TOKEN_ENV} 或加 --token。", file=sys.stderr)

    print(f"正在加载模型 {args.model} …")
    try:
        engine = build_engine(args.model, args.device, web_default=not args.no_web)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 2

    from sinai_nn.chat.keys import KeyStore
    from sinai_nn.chat.users import UserStore
    from sinai_nn.chat.usage import UsageStore
    key_store = KeyStore()
    user_store = UserStore()
    usage_store = UsageStore()
    handler = make_handler(engine, token=args.token, cors_origin=args.cors_origin,
                           key_store=key_store, user_store=user_store,
                           usage_store=usage_store)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    auth = "已启用" if args.token.strip() else "未启用（仅建议本机使用）"
    print(f"SinAI API 已启动：http://{args.host}:{args.port}")
    print(f"设备 {device_name()}；鉴权 {auth}；CORS "
          f"{args.cors_origin or '关闭'}")
    print(f"打开 http://{args.host}:{args.port}/console 进入开放平台控制台；Ctrl+C 停止")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n正在停止…")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
