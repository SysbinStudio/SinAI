"""API 用量记录：按调用身份累计 token 消耗，供开放平台「用量统计」页展示。

设计要点：
- 本项目的 token 就是单个字符（字符级模型），所以 token 数直接按 len() 计。
- 落盘 data/api_usage.json（已 gitignore），进程重启仍保留；用线程锁保护
  并发写入，最多保留 MAX_RECORDS 条，避免文件无限增大。
- owner 为归属账号：登录用户用其用户名，主 token/匿名调用记 "master"/"anonymous"。
  用户只能查自己的用量，管理员可查全部。
- 只依赖标准库，传入自定义 path 即可离线测试。
"""

import json
import os
import threading
import time

USAGE_FILE = "data/api_usage.json"
MAX_RECORDS = 5000


class UsageStore:
    """线程安全的 token 用量仓库，JSON 文件持久化。"""

    def __init__(self, path=None, max_records=MAX_RECORDS):
        from sinai_nn.paths import project_path
        self.path = path or project_path(*USAGE_FILE.split("/"))
        self.max_records = max_records
        self._lock = threading.Lock()
        self._records = []
        self._load()

    # ---------- 持久化 ----------
    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            records = data.get("records", []) if isinstance(data, dict) else []
            self._records = [r for r in records if isinstance(r, dict)
                             and isinstance(r.get("ts"), int)]
        except (OSError, ValueError):
            self._records = []

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({"records": self._records}, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    # ---------- 记录 ----------
    def record(self, owner, endpoint, prompt_tokens=0, completion_tokens=0,
               model="sinai-chat"):
        """记一次调用；token 数按字符计，负数收敛到 0。"""
        prompt_tokens = max(0, int(prompt_tokens or 0))
        completion_tokens = max(0, int(completion_tokens or 0))
        entry = {
            "ts": int(time.time()),
            "owner": str(owner or "anonymous"),
            "endpoint": str(endpoint or "unknown"),
            "model": str(model or "sinai-chat"),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        with self._lock:
            self._records.append(entry)
            if len(self._records) > self.max_records:
                self._records = self._records[-self.max_records:]
            self._save()
        return entry

    # ---------- 查询 ----------
    def summary(self, owner=None):
        """按 owner 过滤后返回汇总；owner=None 表示全部。

        返回今日/累计调用数、token 数，按模型与按日的拆分，以及最近明细。
        """
        with self._lock:
            records = [dict(r) for r in self._records
                       if owner is None or r.get("owner") == owner]
        records.sort(key=lambda r: r["ts"], reverse=True)
        today = time.strftime("%Y-%m-%d")
        today_records = [r for r in records
                         if time.strftime("%Y-%m-%d", time.localtime(r["ts"])) == today]
        by_model = {}
        by_day = {}
        for r in records:
            day = time.strftime("%Y-%m-%d", time.localtime(r["ts"]))
            mb = by_model.setdefault(r["model"], {"calls": 0, "total_tokens": 0})
            mb["calls"] += 1
            mb["total_tokens"] += r["total_tokens"]
            db = by_day.setdefault(day, {"calls": 0, "total_tokens": 0})
            db["calls"] += 1
            db["total_tokens"] += r["total_tokens"]

        def totals(items):
            return {
                "calls": len(items),
                "prompt_tokens": sum(r["prompt_tokens"] for r in items),
                "completion_tokens": sum(r["completion_tokens"] for r in items),
                "total_tokens": sum(r["total_tokens"] for r in items),
            }

        return {
            "today": totals(today_records),
            "all_time": totals(records),
            "by_model": by_model,
            "by_day": dict(sorted(by_day.items())),
            "recent": records[:20],
        }
