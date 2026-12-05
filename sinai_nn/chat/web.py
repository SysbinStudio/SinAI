"""轻量 Web 检索：纯标准库，不引入第三方依赖。

设计取舍：
- 只用来给思维链提供**证据**，不负责生成答案；
- 默认走系统代理，代理不可用时自动尝试直连（本机代理 502 的场景）；
- 结果落盘缓存，避免重复请求；任何失败都静默返回空列表，绝不打断对话；
- 解析 Bing HTML 的 ``li.b_algo`` 块。页面结构变了就返回空列表，
  由调用方降级到离线知识库，不会白屏或抛栈。
"""

import html as html_module
import ipaddress
import json
import os
import re
import socket
import time
import urllib.parse
import urllib.request

from ..paths import PROJECT_ROOT

CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "web_cache")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SinAI-Research/0.2"

_TITLE_RE = re.compile(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.S)
_TAG_RE = re.compile(r"<[^>]+>")

# 用户给 URL 时的安全边界
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain"}
_MAX_REDIRECTS = 5
_MAX_URL_BYTES = 200_000
_PAGE_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)\b[^>]*>.*?</\1>", re.S | re.I)
_BLOCK_TAG_RE = re.compile(r"</?(p|div|br|h[1-6]|li|tr|section|article)\b[^>]*>", re.I)


def _clean(fragment):
    return html_module.unescape(_TAG_RE.sub("", fragment or "")).strip()


def _cache_path(query):
    key = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", query).strip("_")[:80] or "empty"
    return os.path.join(CACHE_DIR, key + ".json")


def _read_cache(query, max_age):
    path = _cache_path(query)
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if time.time() - payload.get("ts", 0) <= max_age:
            return payload.get("results", [])
    except (OSError, ValueError, TypeError):
        pass
    return []


def _write_cache(query, results):
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(_cache_path(query), "w", encoding="utf-8") as handle:
            json.dump({"ts": time.time(), "results": results}, handle, ensure_ascii=False)
    except OSError:
        pass


def _fetch(url, opener, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, "ignore")


def _openers(force_direct=False):
    """先系统代理，失败再直连；本机代理 502 时直连可用。"""
    system = urllib.request.build_opener()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return [direct] if force_direct else [system, direct]


def _parse_bing(page, limit):
    """解析搜索结果页；结构变化时返回空列表，交给上层降级。"""
    results = []
    for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        match = _TITLE_RE.search(block)
        if not match:
            continue
        url, title = match.group(1), _clean(match.group(2))
        snippet_match = _SNIPPET_RE.search(block)
        snippet = _clean(snippet_match.group(1)) if snippet_match else ""
        if not title:
            continue
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= limit:
            break
    return results


def web_search(query, limit=5, timeout=8, max_age=3600, force_direct=False):
    """检索网页证据。

    返回 ``[{"title", "url", "snippet"}, ...]``；网络、解析、缓存任一环节
    失败都返回空列表。``max_age`` 为缓存秒数，0 表示禁用缓存。
    """
    query = (query or "").strip()
    if not query:
        return []

    if max_age > 0:
        cached = _read_cache(query, max_age)
        if cached:
            return cached[:limit]

    url = "https://www.bing.com/search?q=" + urllib.parse.quote(query)
    last_error = None
    for opener in _openers(force_direct):
        try:
            results = _parse_bing(_fetch(url, opener, timeout), limit)
            if results:
                if max_age > 0:
                    _write_cache(query, results)
                return results
            last_error = "no results parsed"
        except Exception as exc:  # 网络/解析统一降级，不打断对话
            last_error = f"{type(exc).__name__}: {exc}"
    if last_error:
        print(f"[web] 检索不可用，已降级：{last_error}")
    return []


# ---------------------------------------------------------------------------
# 用户提供的 URL：严格只允许 http/https 公网地址
# ---------------------------------------------------------------------------

def _is_forbidden_ip(address):
    """回环/内网/链路本地/保留地址一律拒绝。"""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True
    return (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def validate_url(url):
    """校验用户 URL，返回规范化原文；不安全则抛 ValueError。

    域名会先解析再逐个 IP 检查，挡掉「域名解析到 127.0.0.1」这类绕过。
    重定向也走同一套校验（见 _SafeRedirectHandler）。
    """
    raw = (url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("只允许 http / https 链接")
    if not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("链接格式不对，或不允许带账号密码")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("链接缺少主机名")
    if host in _BLOCKED_HOSTNAMES or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("不允许访问本机或内网地址")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port)
        except socket.gaierror as exc:
            raise ValueError("域名解析失败") from exc
        if not infos:
            raise ValueError("域名解析失败")
        if any(_is_forbidden_ip(info[4][0]) for info in infos):
            raise ValueError("域名解析到内网地址，已拒绝")
    else:
        if _is_forbidden_ip(literal):
            raise ValueError("不允许访问内网 IP")
    return urllib.parse.urlunparse(parsed)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """每一跳重定向都重新做安全校验，并限制跳数。"""

    def __init__(self):
        self.count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        self.count += 1
        if self.count > _MAX_REDIRECTS:
            raise ValueError("重定向次数过多")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_openers(force_direct=False):
    system = urllib.request.build_opener(_SafeRedirectHandler())
    direct = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _SafeRedirectHandler())
    return [direct] if force_direct else [system, direct]


def html_to_text(page, max_chars=4000):
    """从 HTML 里抽标题和正文；去掉 script/style，保留段落换行。"""
    match = _PAGE_TITLE_RE.search(page or "")
    title = _clean(match.group(1)) if match else ""
    body = _SCRIPT_STYLE_RE.sub(" ", page or "")
    body = _PAGE_TITLE_RE.sub(" ", body)
    body = _BLOCK_TAG_RE.sub("\n", body)
    lines = [re.sub(r"\s+", " ", line).strip()
             for line in html_module.unescape(_TAG_RE.sub(" ", body)).splitlines()]
    return title, "\n".join(line for line in lines if line)[:max_chars]


def fetch_url(url, max_bytes=_MAX_URL_BYTES, max_chars=4000,
              timeout=8, force_direct=False):
    """读取用户给的公开网页，返回 ``{"url", "title", "text"}``。

    只接受 http/https 公网地址；重定向、响应大小都有上限。安全校验失败
    抛 ValueError，网络失败也统一抛 ValueError，方便调用方给出中文提示。
    """
    target = validate_url(url)
    last_error = None
    for opener in _safe_openers(force_direct):
        try:
            request = urllib.request.Request(target, headers={"User-Agent": USER_AGENT})
            with opener.open(request, timeout=timeout) as response:
                validate_url(response.geturl())
                charset = response.headers.get_content_charset() or "utf-8"
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError("页面太大，已停止读取")
                page = data.decode(charset, "ignore")
            title, text = html_to_text(page, max_chars)
            return {"url": target, "title": title, "text": text}
        except ValueError:
            raise
        except Exception as exc:  # 网络失败统一转成可展示的中文错误
            last_error = f"{type(exc).__name__}: {exc}"
    raise ValueError(f"无法读取该链接：{last_error}")


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "Python 是什么"
    for index, item in enumerate(web_search(query, limit=3), 1):
        print(f"{index}. {item['title']}")
        print(f"   {item['snippet'][:160]}")
        print(f"   {item['url']}")
