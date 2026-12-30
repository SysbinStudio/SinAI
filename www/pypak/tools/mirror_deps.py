#!/usr/bin/env python3
"""从上游 PyPI 镜像拉取依赖 wheel 到 SysbinPyPak 的 packages/ 目录。

用法示例：
    python tools/mirror_deps.py --package numpy --version 2.2.6
    python tools/mirror_deps.py --package numpy --version 2.2.6 --pythons cp312,cp313 --platforms win_amd64

下载的 wheel 会校验上游索引提供的 sha256，并为每个包自动生成
simple/<规范化包名>/index.php 入口（无需服务器 rewrite 配置）。
"""
from __future__ import annotations

import argparse
import hashlib
import html
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
DEFAULT_PYTHONS = "cp310,cp311,cp312,cp313"
DEFAULT_PLATFORMS = "win_amd64,manylinux_2_17_x86_64.manylinux2014_x86_64"


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def fetch_text(url: str) -> str:
    """优先 urllib，失败则退回 curl（部分 Windows 环境 pip/urllib 代理异常）。"""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SysbinPyPak-mirror/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        out = subprocess.check_output(["curl", "-sS", "--max-time", "30", url])
        return out.decode("utf-8", errors="replace")


def fetch_binary(url: str, dest: Path) -> None:
    """下载文件到 dest，校验 sha256 后原子替换。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SysbinPyPak-mirror/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception:
            subprocess.check_call(["curl", "-fL", "-sS", "--max-time", "300", "-o", str(tmp), url])
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_links(index_url: str, package: str) -> list[tuple[str, str, str]]:
    """返回 [(file_name, absolute_url, sha256)]。"""
    page = fetch_text(index_url.rstrip("/") + "/" + normalize(package) + "/")
    base = index_url.rstrip("/") + "/" + normalize(package) + "/"
    out = []
    for raw in re.findall(r'href="([^"]+)"', page):
        link = html.unescape(raw)
        file_name = link.rsplit("#", 1)[0].rstrip("/").split("/")[-1]
        if not file_name.endswith(".whl"):
            continue
        digest = ""
        if "#sha256=" in link:
            digest = link.split("#sha256=", 1)[1].strip().lower()
        out.append((file_name, urllib.parse.urljoin(base, link.rsplit("#", 1)[0]), digest))
    return out


def ensure_simple_entry(simple_dir: Path, norm: str) -> Path:
    """为包创建 simple/<norm>/index.php 静态入口，避免依赖服务器 rewrite。"""
    entry = simple_dir / norm / "index.php"
    entry.parent.mkdir(parents=True, exist_ok=True)
    if not entry.exists():
        entry.write_text(
            "<?php\n"
            "/** 固定入口：GET /pypak/simple/" + norm + "/（依赖镜像自动生成） */\n"
            "declare(strict_types=1);\n"
            "$packageName = '" + norm + "';\n"
            "require __DIR__ . '/../package.php';\n",
            encoding="utf-8",
        )
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description="Mirror PyPI dependency wheels into SysbinPyPak")
    ap.add_argument("--index", default=DEFAULT_INDEX, help="上游 PEP 503 simple 索引")
    ap.add_argument("--package", required=True, help="要镜像的包名，如 numpy")
    ap.add_argument("--version", default="", help="只镜像指定版本；留空取索引中最新 wheel 版本")
    ap.add_argument("--pythons", default=DEFAULT_PYTHONS, help="逗号分隔的 Python tag，如 cp310,cp312")
    ap.add_argument("--platforms", default=DEFAULT_PLATFORMS, help="逗号分隔的平台 tag")
    ap.add_argument("--packages-dir", default=str(ROOT / "packages"))
    ap.add_argument("--simple-dir", default=str(ROOT / "simple"))
    args = ap.parse_args()

    packages_dir = Path(args.packages_dir)
    simple_dir = Path(args.simple_dir)
    pythons = {x.strip() for x in args.pythons.split(",") if x.strip()}
    platforms = {x.strip() for x in args.platforms.split(",") if x.strip()}

    links = parse_links(args.index, args.package)
    if not links:
        print(f"未在上游找到 {args.package} 的 wheel", file=sys.stderr)
        return 1

    version = args.version
    if not version:
        versions = sorted({fn.split("-")[1] for fn, _, _ in links})
        version = versions[-1] if versions else ""

    selected = []
    for fn, url, digest in links:
        if f"-{version}-" not in fn:
            continue
        *_, py_tag, abi_tag, plat_tag = fn[:-4].split("-")
        if pythons and (py_tag not in pythons or abi_tag != py_tag):
            continue
        if platforms and plat_tag not in platforms:
            continue
        selected.append((fn, url, digest))

    if not selected:
        print(f"没有匹配 {args.package}=={version} 的 wheel（{pythons} / {platforms}）", file=sys.stderr)
        return 1

    packages_dir.mkdir(parents=True, exist_ok=True)
    for fn, url, digest in sorted(selected):
        dest = packages_dir / fn
        if dest.exists() and (not digest or sha256_file(dest) == digest):
            print(f"SKIP  {fn} (已存在且校验通过)")
            continue
        print(f"GET   {fn}  <- {url}")
        fetch_binary(url, dest)
        got = sha256_file(dest)
        if digest and got != digest:
            dest.unlink()
            print(f"FAIL  {fn} sha256 不匹配：期望 {digest}，实际 {got}", file=sys.stderr)
            return 1
        print(f"OK    {fn}  {dest.stat().st_size / 1024 / 1024:.2f} MB  sha256={got[:16]}...")

    entry = ensure_simple_entry(simple_dir, normalize(args.package))
    print(f"ENTRY {entry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
