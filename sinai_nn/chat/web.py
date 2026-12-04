"""轻量 Web 检索：纯标准库，不引入第三方依赖。

设计取舍：
- 只用来给思维链提供**证据**，不负责生成答案；
- 默认走系统代理，代理不可用时自动尝试直连（本机代理 502 的场景）；
- 结果落盘缓存，避免重复请求；任何失败都静默返回空列表，绝不打断对话；
- 解析 Bing HTML 的 ``li.b_algo`` 块。页面结构变了就返回空列表，
  由调用方降级到离线知识库，不会白屏或抛栈。
"""

import html as html_module
import json
import os
import re
import time
import urllib.parse
import urllib.request

from ..paths import PROJECT_ROOT

CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "web_cache")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SinAI-Research/0.2"

_TITLE_RE = re.compile(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.S)
_TAG_RE = re.compile(r"<[^>]+>")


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


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "Python 是什么"
    for index, item in enumerate(web_search(query, limit=3), 1):
        print(f"{index}. {item['title']}")
        print(f"   {item['snippet'][:160]}")
        print(f"   {item['url']}")
