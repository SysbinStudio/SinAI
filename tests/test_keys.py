"""API Key 管理与自助创建端点的离线测试（临时文件，不加载真实模型）。"""

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from api_server import ApiEngine, make_handler
from sinai_nn.chat.keys import KEY_PREFIX, KeyStore


class FakeEngine(ApiEngine):
    def __init__(self):
        pass

    def health(self):
        return {"status": "ok", "model": "fake.npz", "device": "CPU (NumPy)",
                "vocab_size": 10, "knowledge_entries": 3}

    def ask(self, question, temperature=0.8, seed=42, max_new=30, instruction=None):
        return {"question": question, "parts": [], "answer": "回答：" + question}

    def reason(self, question, use_web=True, instruction=None):
        return {"question": question, "answer": "推理答案", "trace": []}


class TestKeyStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "keys.json")
        self.store = KeyStore(path=self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_returns_plain_and_persists_hash_only(self):
        plain, rec = self.store.create("我的网站")
        self.assertTrue(plain.startswith(KEY_PREFIX))
        self.assertNotIn(plain, json.dumps(self.store.list_keys(), ensure_ascii=False))
        # 重新加载仍有效，且文件里没有明文
        reloaded = KeyStore(path=self.path)
        self.assertTrue(reloaded.is_valid(plain))
        with open(self.path, encoding="utf-8") as handle:
            self.assertNotIn(plain, handle.read())
        self.assertTrue(rec["masked"].endswith("••••"))

    def test_invalid_and_revoked(self):
        plain, _ = self.store.create("测试")
        self.assertFalse(self.store.is_valid("sk-sinai-wrong"))
        self.assertTrue(self.store.revoke("测试"))
        self.assertFalse(self.store.is_valid(plain))
        self.assertFalse(self.store.revoke("测试"))  # 重复撤销不命中

    def test_name_validation_and_limit(self):
        with self.assertRaises(ValueError):
            self.store.create("")
        with self.assertRaises(ValueError):
            self.store.create("x" * 41)
        # 同一 IP 一分钟最多 5 个
        for i in range(5):
            self.store.create("k%d" % i, ip="1.2.3.4")
        with self.assertRaises(PermissionError):
            self.store.create("k6", ip="1.2.3.4")

    def test_list_is_masked(self):
        self.store.create("应用")
        for item in self.store.list_keys():
            self.assertNotIn("hash", item)
            self.assertNotIn("key", item)
            self.assertIn("••••", item["masked"])


class TestKeyEndpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = KeyStore(path=os.path.join(self.tmp.name, "keys.json"))
        self.engine = FakeEngine()
        self.server = None
        self.thread = None

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=2)
        self.tmp.cleanup()

    def start(self, token=""):
        handler = make_handler(self.engine, token=token, key_store=self.store)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_port

    def request(self, path, payload=None, headers=None, method=None):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else None

    def test_newkey_then_use_key_to_ask(self):
        self.start(token="admin-secret")
        # 创建无需鉴权
        status, body = self.request("/api/newkey", {"name": "脚本"})
        self.assertEqual(status, 200)
        key = body["key"]
        self.assertTrue(key.startswith(KEY_PREFIX))
        self.assertIn("只显示这一次", body["message"])
        self.assertNotIn("hash", body)  # 哈希不回给客户端
        # 主 token 和用户 Key 都能调用问答
        status, _ = self.request("/api/ask", {"question": "你好"},
                                 {"Authorization": "Bearer " + key,
                                  "Content-Type": "application/json"})
        self.assertEqual(status, 200)
        status, _ = self.request("/api/ask", {"question": "你好"},
                                 {"Authorization": "Bearer admin-secret",
                                  "Content-Type": "application/json"})
        self.assertEqual(status, 200)
        # 无凭证被拒
        status, body = self.request("/api/ask", {"question": "你好"},
                                    {"Content-Type": "application/json"})
        self.assertEqual(status, 401)

    def test_admin_endpoints_require_master_token(self):
        self.start(token="admin-secret")
        status, _ = self.request("/api/newkey", {"name": "客户端"})
        self.assertEqual(status, 200)
        # 用户 Key 不能列、不能删
        _, created = self.request("/api/newkey", {"name": "另一个"})
        user_key = created["key"]
        status, body = self.request("/api/keys", headers={"Authorization": "Bearer " + user_key})
        self.assertEqual(status, 403)
        status, body = self.request("/api/revoke", {"name": "客户端"},
                                    {"Authorization": "Bearer " + user_key,
                                     "Content-Type": "application/json"})
        self.assertEqual(status, 403)
        # 主 token 可以
        status, body = self.request("/api/keys",
                                    headers={"Authorization": "Bearer admin-secret"})
        self.assertEqual(status, 200)
        self.assertEqual(body["count"], 2)
        status, body = self.request("/api/revoke", {"name": "客户端"},
                                    {"Authorization": "Bearer admin-secret",
                                     "Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertTrue(body["revoked"])

    def test_bad_request_and_rate_limit(self):
        self.start()
        status, body = self.request("/api/newkey", {"name": ""})
        self.assertEqual(status, 400)
        for i in range(5):
            self.request("/api/newkey", {"name": "k%d" % i})
        status, body = self.request("/api/newkey", {"name": "k6"})
        self.assertEqual(status, 429)


if __name__ == "__main__":
    unittest.main()
