"""开放平台账号系统与用量统计的离线测试（临时文件，不加载真实模型）。"""

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from api_server import ApiEngine, make_handler
from sinai_nn.chat.usage import UsageStore
from sinai_nn.chat.users import UserStore


class FakeEngine(ApiEngine):
    def __init__(self):
        pass

    def health(self):
        return {"status": "ok", "model": "fake.npz", "device": "CPU",
                "vocab_size": 10, "knowledge_entries": 3}

    def ask(self, question, temperature=0.8, seed=42, max_new=30, instruction=None):
        return {"question": question, "parts": [], "answer": "回答：" + question}

    def reason(self, question, use_web=True, instruction=None):
        return {"question": question, "answer": "推理答案", "trace": []}


class TestUserStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "users.json")
        self.store = UserStore(path=self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_login_session_logout(self):
        session, info = self.store.register("alice", "secret123")
        self.assertTrue(session.startswith("sess-"))
        self.assertTrue(info["is_admin"])  # 首个用户是管理员
        self.assertEqual(self.store.username_for_session(session), "alice")
        session2, _ = self.store.login("alice", "secret123")
        self.assertEqual(self.store.username_for_session(session2), "alice")
        self.assertTrue(self.store.logout(session))
        self.assertIsNone(self.store.username_for_session(session))

    def test_password_hashed_and_persisted(self):
        self.store.register("bob", "secret123")
        with open(self.path, encoding="utf-8") as handle:
            raw = handle.read()
        self.assertNotIn("secret123", raw)
        reloaded = UserStore(path=self.path)
        session, _ = reloaded.login("bob", "secret123")
        self.assertIsNotNone(session)

    def test_bad_login_and_duplicate(self):
        self.store.register("carol", "secret123")
        self.assertEqual(self.store.login("carol", "wrong"), (None, None))
        with self.assertRaises(ValueError):
            self.store.register("carol", "secret123")
        with self.assertRaises(ValueError):
            self.store.register("ab", "secret123")  # 用户名过短
        with self.assertRaises(ValueError):
            self.store.register("dave", "123")     # 密码过短

    def test_second_user_not_admin(self):
        self.store.register("first", "secret123")
        _, info = self.store.register("second", "secret123")
        self.assertFalse(info["is_admin"])


class TestUsageStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "usage.json")
        self.store = UsageStore(path=self.path, max_records=100)

    def tearDown(self):
        self.tmp.cleanup()

    def test_record_and_summary_by_owner(self):
        self.store.record("alice", "/api/ask", 10, 20, "sinai-chat")
        self.store.record("alice", "/api/reason", 5, 8, "sinai-reason")
        self.store.record("bob", "/api/ask", 3, 4, "sinai-chat")
        alice = self.store.summary("alice")
        self.assertEqual(alice["all_time"]["calls"], 2)
        self.assertEqual(alice["all_time"]["total_tokens"], 43)
        self.assertIn("sinai-chat", alice["by_model"])
        self.assertEqual(len(alice["recent"]), 2)
        bob = self.store.summary("bob")
        self.assertEqual(bob["all_time"]["calls"], 1)
        allsum = self.store.summary()
        self.assertEqual(allsum["all_time"]["calls"], 3)

    def test_persistence_and_cap(self):
        for i in range(120):
            self.store.record("alice", "/api/ask", 1, 1)
        reloaded = UsageStore(path=self.path, max_records=100)
        self.assertEqual(reloaded.summary("alice")["all_time"]["calls"], 100)


class TestPlatformEndpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = self.tmp.name
        self.users = UserStore(path=os.path.join(base, "users.json"))
        self.usage = UsageStore(path=os.path.join(base, "usage.json"))
        from sinai_nn.chat.keys import KeyStore
        self.keys = KeyStore(path=os.path.join(base, "keys.json"))
        self.server = None
        self.thread = None

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=2)
        self.tmp.cleanup()

    def start(self):
        handler = make_handler(FakeEngine(), key_store=self.keys,
                               user_store=self.users, usage_store=self.usage)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_port

    def request(self, path, payload=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else None

    def test_register_login_me_flow(self):
        self.start()
        status, body = self.request("/api/me")
        self.assertFalse(body["logged_in"])
        status, body = self.request("/api/register", {"username": "alice", "password": "secret123"})
        self.assertEqual(status, 200)
        token = body["token"]
        status, body = self.request("/api/me", token=token)
        self.assertTrue(body["logged_in"])
        self.assertEqual(body["username"], "alice")
        self.assertTrue(body["is_admin"])
        status, _ = self.request("/api/logout", {}, token=token)
        self.assertEqual(status, 200)
        _, body = self.request("/api/me", token=token)
        self.assertFalse(body["logged_in"])

    def test_usage_recorded_on_ask(self):
        self.start()
        _, reg = self.request("/api/register", {"username": "alice", "password": "secret123"})
        token = reg["token"]
        status, _ = self.request("/api/ask", {"question": "你好"}, token=token)
        self.assertEqual(status, 200)
        status, summary = self.request("/api/usage", token=token)
        self.assertEqual(status, 200)
        self.assertEqual(summary["all_time"]["calls"], 1)
        self.assertGreater(summary["all_time"]["total_tokens"], 0)

    def test_user_can_only_manage_own_keys_and_usage(self):
        self.start()
        _, a = self.request("/api/register", {"username": "admin1", "password": "secret123"})
        _, b = self.request("/api/register", {"username": "user2", "password": "secret123"})
        at, bt = a["token"], b["token"]
        self.request("/api/newkey", {"name": "管理员的Key"}, token=at)
        self.request("/api/newkey", {"name": "用户的Key"}, token=bt)
        _, alice = self.request("/api/keys", token=at)
        _, bob = self.request("/api/keys", token=bt)
        self.assertEqual(alice["count"], 2)  # 管理员看全部
        self.assertEqual(bob["count"], 1)    # 用户只看自己
        self.assertEqual(bob["keys"][0]["name"], "用户的Key")


if __name__ == "__main__":
    unittest.main()
