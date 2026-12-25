"""HTTP API 端到端测试：注入假 engine、绑定随机端口，不加载真实模型。"""

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from api_server import MAX_BODY, ApiEngine, make_handler


class FakeEngine(ApiEngine):
    def __init__(self):
        # 不调用父类构造：测试不需要真实模型
        self.calls = []

    def health(self):
        return {"status": "ok", "model": "fake.npz", "device": "CPU (NumPy)",
                "vocab_size": 10, "knowledge_entries": 3}

    def ask(self, question, temperature=0.8, seed=42, max_new=30, instruction=None):
        from sinai_nn.chat.prompt import parse_instruction
        self.calls.append(("ask", question, temperature, seed, max_new, instruction))
        knowledge = parse_instruction(instruction)["knowledge"] if instruction else ""
        text = ("注入:" + knowledge) if knowledge else question
        return {"question": question,
                "parts": [{"source": "知识库", "text": "回答：" + text}],
                "answer": f"[知识库] 回答：{text}"}

    def reason(self, question, use_web=True, instruction=None):
        self.calls.append(("reason", question, use_web, instruction))
        return {"question": question, "answer": "推理答案",
                "trace": [{"step": "综合", "detail": "引用 内置常识"}]}


class ApiTestCase(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.token = ""
        self.cors = ""
        self.server = None
        self.thread = None

    def start(self, token="", cors=""):
        self.token = token
        self.cors = cors
        handler = make_handler(self.engine, token=token, cors_origin=cors)
        # 随机端口偶发撞上上一轮 TIME_WAIT，重试几次再放弃
        for attempt in range(5):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
                break
            except OSError:
                if attempt == 4:
                    raise
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_port

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=2)

    def request(self, path, payload=None, headers=None, method=None):
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw else None, resp.headers
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else None, exc.headers

    def auth_headers(self, token=None):
        return { "Content-Type": "application/json",
                 "Authorization": "Bearer " + (token if token is not None else self.token)}

    def test_health_and_root(self):
        self.start()
        status, body, _ = self.request("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["knowledge_entries"], 3)
        status, body, _ = self.request("/")
        self.assertEqual(status, 200)
        self.assertTrue(any("/api/ask" in key for key in body["endpoints"]))

    def test_ask_endpoint(self):
        self.start()
        status, body, _ = self.request("/api/ask", {"question": "你好"},
                                       self.auth_headers())
        self.assertEqual(status, 200)
        self.assertEqual(body["parts"][0]["source"], "知识库")
        self.assertIn("回答：你好", body["answer"])
        self.assertEqual(self.engine.calls[0][0], "ask")

    def test_ask_passes_options(self):
        self.start()
        self.request("/api/ask", {"question": "算一下", "temperature": 0.5,
                                  "max_new": 12, "seed": 7}, self.auth_headers())
        self.assertEqual(self.engine.calls[0][1:], ("算一下", 0.5, 7, 12, ""))

    def test_reason_endpoint(self):
        self.start()
        status, body, _ = self.request("/api/reason",
                                       {"question": "素数是什么", "use_web": False},
                                       self.auth_headers())
        self.assertEqual(status, 200)
        self.assertEqual(body["answer"], "推理答案")
        self.assertEqual(body["trace"][0]["step"], "综合")
        self.assertFalse(self.engine.calls[0][2])

    def test_reason_web_default_from_engine(self):
        self.engine.web_default = False
        self.start()
        self.request("/api/reason", {"question": "素数是什么"}, self.auth_headers())
        self.assertFalse(self.engine.calls[0][2])  # 未传 use_web 时沿用 engine 默认
        self.request("/api/reason", {"question": "素数是什么", "use_web": True},
                     self.auth_headers())
        self.assertTrue(self.engine.calls[1][2])  # 请求里显式覆盖

    def test_missing_or_empty_question(self):
        self.start()
        for payload in ({}, {"question": ""}, {"question": "   "},
                        {"question": 123}):
            status, body, _ = self.request("/api/ask", payload, self.auth_headers())
            self.assertEqual(status, 400)
            self.assertEqual(body["error"]["code"], "bad_request")

    def test_option_ranges(self):
        self.start()
        bad = [
            {"question": "x", "temperature": 5},
            {"question": "x", "max_new": 0},
            {"question": "x", "seed": -1},
            {"question": "x", "use_web": "yes"},
        ]
        for payload in bad:
            endpoint = "/api/reason" if "use_web" in payload else "/api/ask"
            status, body, _ = self.request(endpoint, payload, self.auth_headers())
            self.assertEqual(status, 400, payload)

    def test_unknown_path_and_method(self):
        self.start()
        status, body, _ = self.request("/nope")
        self.assertEqual(status, 404)
        status, body, _ = self.request("/health", {"x": 1}, self.auth_headers(),
                                       method="POST")
        self.assertEqual((status, body["error"]["code"]), (404, "not_found"))

    def test_token_required(self):
        self.start(token="secret")
        status, body, _ = self.request("/health")
        self.assertEqual((status, body["error"]["code"]), (401, "unauthorized"))
        status, body, _ = self.request("/api/ask", {"question": "你好"},
                                       {"Content-Type": "application/json",
                                        "Authorization": "Bearer wrong"})
        self.assertEqual(status, 401)
        status, body, _ = self.request("/api/ask", {"question": "你好"},
                                       self.auth_headers("secret"))
        self.assertEqual(status, 200)

    def test_cors_headers_and_preflight(self):
        self.start(cors="*")
        status, _, headers = self.request("/health")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        status, _, headers = self.request("/api/ask", method="OPTIONS",
                                          headers={"Origin": "https://x.example"})
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        self.assertIn("POST", headers.get("Access-Control-Allow-Methods", ""))

    def test_cors_off_by_default(self):
        self.start()
        _, _, headers = self.request("/health")
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def test_body_size_limit(self):
        self.start()
        # 直接发超长原始 body，绕过 json.dumps 的便利路径
        raw = json.dumps({"question": "x" * (MAX_BODY + 10)}).encode("utf-8")
        req = urllib.request.Request(self.base + "/api/ask", data=raw,
                                     headers=self.auth_headers())
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                status, body = resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status, body = exc.code, json.loads(exc.read().decode("utf-8"))
        self.assertEqual(status, 413)
        self.assertEqual(body["error"]["code"], "payload_too_large")

    def test_invalid_json(self):
        self.start()
        req = urllib.request.Request(
            self.base + "/api/ask", data=b"{not json", headers=self.auth_headers())
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

    # ---------- OpenAI 兼容端点 ----------
    def test_models_endpoint(self):
        self.start()
        status, body, _ = self.request("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "list")
        ids = [item["id"] for item in body["data"]]
        self.assertIn("sinai-chat", ids)
        self.assertIn("sinai-reason", ids)
        self.assertTrue(all(item["object"] == "model" for item in body["data"]))

    def test_chat_completions_basic(self):
        self.start()
        payload = {"model": "sinai-chat",
                   "messages": [{"role": "system", "content": "你是助手"},
                                {"role": "user", "content": "你好"}]}
        status, body, _ = self.request("/v1/chat/completions", payload,
                                       self.auth_headers())
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "chat.completion")
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertEqual(body["model"], "sinai-chat")
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], "推理答案")
        self.assertEqual(self.engine.calls[0][0], "reason")  # sinai-chat 路由到推理链
        self.assertEqual(choice["finish_reason"], "stop")
        # system 内容计入 prompt_tokens（提示词注入入口）
        self.assertEqual(body["usage"]["prompt_tokens"], len("你是助手") + len("你好"))
        self.assertEqual(body["usage"]["total_tokens"],
                         body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"])

    def test_chat_completions_uses_last_user_message(self):
        self.start()
        payload = {"messages": [{"role": "user", "content": "第一句"},
                                {"role": "assistant", "content": "回答"},
                                {"role": "user", "content": "最后一句"}]}
        status, body, _ = self.request("/v1/chat/completions", payload,
                                       self.auth_headers())
        self.assertEqual(status, 200)
        self.assertEqual(self.engine.calls[0][1], "最后一句")  # 取最后一条 user 消息
        self.assertEqual(body["choices"][0]["message"]["content"], "推理答案")

    def test_chat_completions_reason_model(self):
        self.start()
        payload = {"model": "sinai-reason",
                   "messages": [{"role": "user", "content": "素数是什么"}],
                   "use_web": False}
        status, body, _ = self.request("/v1/chat/completions", payload,
                                       self.auth_headers())
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "推理答案")
        self.assertEqual(self.engine.calls[0][0], "reason")

    def test_chat_completions_stream(self):
        self.start()
        payload = {"messages": [{"role": "user", "content": "你好"}],
                   "stream": True}
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self.auth_headers())
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertTrue(resp.headers.get("Content-Type", "").startswith("text/event-stream"))
            raw = resp.read().decode("utf-8")
        frames = [line[len("data: "):] for line in raw.splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(frames[-1], "[DONE]")
        chunks = [json.loads(frame) for frame in frames if frame != "[DONE]"]
        self.assertTrue(any(chunk["object"] == "chat.completion.chunk" for chunk in chunks))
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        content = "".join(chunk["choices"][0]["delta"].get("content", "")
                          for chunk in chunks)
        self.assertIn("推理答案", content)

    def test_chat_completions_validation(self):
        self.start()
        bad = [
            {"messages": []},
            {"messages": "不是数组"},
            {"messages": [{"role": "assistant", "content": "没有 user"}]},
            {"messages": [{"role": "user", "content": ""}]},
            {"messages": [{"role": "user", "content": "x"}], "model": 123},
            {"messages": [{"role": "user", "content": "x"}], "temperature": 3},
            {"messages": [{"role": "user", "content": "x"}], "stream": "yes"},
        ]
        for payload in bad:
            status, body, _ = self.request("/v1/chat/completions", payload,
                                           self.auth_headers())
            self.assertEqual(status, 400, payload)
            self.assertEqual(body["error"]["code"], "bad_request")

    def test_chat_completions_requires_token(self):
        self.start(token="secret")
        status, body, _ = self.request("/v1/chat/completions",
                                       {"messages": [{"role": "user", "content": "x"}]})
        self.assertEqual((status, body["error"]["code"]), (401, "unauthorized"))


class TestPromptInjection(unittest.TestCase):
    """system / instruction 提示词注入：必须真正传到引擎并影响回答。"""

    def setUp(self):
        self.engine = FakeEngine()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, path, payload):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_openai_system_reaches_engine(self):
        body = self.request("/v1/chat/completions", {
            "messages": [{"role": "system", "content": "背景：小AI用 NumPy 手写"},
                         {"role": "user", "content": "它是什么写的"}]})
        # 「背景：」前缀会被 parse_instruction 剥掉，只留实质内容
        self.assertEqual(body["choices"][0]["message"]["content"], "推理答案")
        self.assertIn("小AI用 NumPy", self.engine.calls[0][3] or "")  # reason 的 instruction 位

    def test_custom_instruction_reaches_engine(self):
        body = self.request("/api/ask", {
            "question": "你好", "instruction": "答复要带 pomelo"})
        self.assertEqual(self.engine.calls[0][5], "答复要带 pomelo")
        self.assertIn("pomelo", body["answer"])

    def test_think_aloud_adds_reasoning_content(self):
        body = self.request("/v1/chat/completions", {
            "model": "sinai-chat", "think_aloud": True,
            "messages": [{"role": "user", "content": "素数是什么"}]})
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], "推理答案")
        self.assertIn("reasoning_content", msg)
        # 蒸馏样本的推理可能是英文，只断言独白结构存在
        self.assertTrue(len(msg["reasoning_content"]) > 10)
        self.assertTrue("思路" in msg["reasoning_content"]
                        or "查" in msg["reasoning_content"])

    def test_think_keyword_in_system_forces_reason(self):
        # 用户没指定 reason 模型，但 system 里要求「一步一步思考」→ 自动走推理
        self.request("/v1/chat/completions", {
            "messages": [{"role": "system", "content": "请一步一步思考"},
                         {"role": "user", "content": "为什么天是蓝的"}]})
        self.assertEqual(self.engine.calls[0][0], "reason")


class TestModelRouting(unittest.TestCase):
    """模型名不变，仅路由行为升级：sinai-chat→推理链，sinai-reason→深度引擎。"""

    class RoutedEngine(FakeEngine):
        """带 model 属性的替身，才会触发 deep_reason 分支。"""

        def __init__(self):
            super().__init__()
            self.model = object()  # 标记"真实引擎"

        def deep_reason(self, question, use_web=None, instruction=None,
                        budget=None, max_hypotheses=None, max_backtracks=None):
            self.calls.append(("deep_reason", question, use_web, instruction))
            return {"question": question, "answer": "深度答案", "nodes": [
                {"stage": "理解", "detail": "问题类型：定义", "confidence": 0.0, "meta": {}},
                {"stage": "综合", "detail": "引用 内置常识", "confidence": 0.9, "meta": {}},
            ]}

    def setUp(self):
        self.engine = self.RoutedEngine()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, payload):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_sinai_chat_routes_to_reason(self):
        body = self.request({"model": "sinai-chat",
                             "messages": [{"role": "user", "content": "素数是什么"}]})
        self.assertEqual(self.engine.calls[0][0], "reason")
        self.assertNotIn("reasoning_content", body["choices"][0]["message"])
        self.assertEqual(body["model"], "sinai-chat")

    def test_sinai_reason_routes_to_deep(self):
        body = self.request({"model": "sinai-reason",
                             "messages": [{"role": "user", "content": "素数是什么"}]})
        self.assertEqual(self.engine.calls[0][0], "deep_reason")
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], "深度答案")
        self.assertIn("reasoning_content", msg)
        self.assertEqual(body["model"], "sinai-reason")

    def test_model_ids_unchanged(self):
        req = urllib.request.Request(self.base + "/v1/models")
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ids = [item["id"] for item in body["data"]]
        self.assertEqual(ids, ["sinai-chat", "sinai-reason"])


if __name__ == "__main__":
    unittest.main()
