"""用户 URL 安全读取、推理接入与推理模式持久化的离线测试。"""

import tempfile
import unittest
from pathlib import Path

from chat_window import load_settings, save_settings
from sinai_nn.chat.reasoning import reason
from sinai_nn.chat.web import html_to_text, validate_url


class TestURLSafety(unittest.TestCase):
    def test_rejects_non_http_and_internal_addresses(self):
        unsafe = (
            "file:///etc/passwd",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "http://127.0.0.1/admin",
            "http://10.1.2.3",
            "http://192.168.1.1",
            "http://172.16.0.1",
            "http://169.254.169.254",
            "http://localhost",
            "http://[::1]",
            "http://user:pass@example.com",
        )
        for url in unsafe:
            with self.assertRaises(ValueError, msg=url):
                validate_url(url)

    def test_accepts_public_url(self):
        self.assertEqual(validate_url("http://8.8.8.8/docs?q=1"),
                         "http://8.8.8.8/docs?q=1")

    def test_domain_resolving_to_private_ip_is_rejected(self):
        from sinai_nn.chat import web

        original = web.socket.getaddrinfo
        web.socket.getaddrinfo = lambda *a, **k: [(2, 1, 6, "", ("10.0.0.5", 80))]
        try:
            with self.assertRaises(ValueError):
                validate_url("http://example.com")
        finally:
            web.socket.getaddrinfo = original

    def test_html_to_text_drops_script_and_title(self):
        page = ("<html><title>示例标题</title><script>alert(1)</script>"
                "<style>body{}</style><p>第一段正文</p><p>第二段正文</p></html>")
        title, text = html_to_text(page)
        self.assertEqual(title, "示例标题")
        self.assertIn("第一段正文", text)
        self.assertIn("第二段正文", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("示例标题", text)


class TestURLInReasoning(unittest.TestCase):
    PAGE = {
        "url": "https://example.com/doc",
        "title": "SinAI 项目说明",
        "text": "SinAI 是一个纯 NumPy 手写 Transformer 对话项目，支持知识库与思维链。",
    }

    def test_reason_uses_fetched_page(self):
        seen = []

        def fetcher(url):
            seen.append(url)
            return dict(self.PAGE)

        def forbidden(*args, **kwargs):
            self.fail("用户 URL 已提供证据时不应再联网检索")

        answer, trace = reason(
            "https://example.com/doc SinAI 是什么",
            web_searcher=forbidden, url_fetcher=fetcher, use_web=False)
        self.assertEqual(seen, ["https://example.com/doc"])
        self.assertTrue(any("用户 URL 已读取" in detail for _, detail in trace))
        self.assertIn("SinAI", answer)

    def test_reason_rejects_internal_url(self):
        def fetcher(url):
            return validate_url(url)

        def forbidden(*args, **kwargs):
            self.fail("被拒绝的 URL 不应触发联网检索")

        answer, trace = reason(
            "http://127.0.0.1/admin 访问这个",
            web_searcher=forbidden, url_fetcher=fetcher, use_web=False)
        self.assertEqual(answer, "")
        self.assertTrue(any("被拒绝" in detail for _, detail in trace))


class TestReasoningModePersistence(unittest.TestCase):
    def test_settings_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "chat_settings.json")
            save_settings(True, path)
            self.assertTrue(load_settings(path)["auto_reason"])
            save_settings(False, path)
            self.assertFalse(load_settings(path)["auto_reason"])

    def test_broken_settings_default_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("not json", encoding="utf-8")
            self.assertFalse(load_settings(str(path))["auto_reason"])


if __name__ == "__main__":
    unittest.main()
