"""API Key 存储：让用户在网页上自助创建 Key 来调用 SinAI API。

设计要点：
- Key 只存哈希不存明文（和 Unix shadow 一个思路）；创建时返回一次明文，
  之后无法再取回，页面只展示前缀方便辨认。
- 落盘到 data/api_keys.json（已 gitignore），进程重启仍有效；用线程锁
  保护并发创建/撤销/校验。
- 主 token（--token）始终是管理员凭证，可列 Key、撤销 Key；用户 Key
  只能调用问答端点，不能管理其他 Key。
- 创建接口刻意开放（用户要先能创建），但做了名称校验、每 IP 限流和
  总量上限，避免被当免费 Key 工厂刷爆。生产公网部署仍应放在网关后面。

模块只依赖标准库，离线可测：传入自定义 path 即可在临时目录跑测试。
"""

import hashlib
import hmac
import json
import os
import secrets
import threading
import time

KEY_PREFIX = "sk-sinai-"
KEY_FILE = "data/api_keys.json"
MAX_KEYS = 100
NAME_MAX = 40
# 同一 IP 一分钟最多创建 5 个 Key
CREATE_WINDOW = 60.0
CREATE_LIMIT = 5


def _hash_key(plain):
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def _mask(plain_or_prefix):
    """页面展示用：sk-sinai-XXXX••••••••，只露前缀。"""
    text = plain_or_prefix or ""
    if len(text) <= len(KEY_PREFIX) + 4:
        return text[:4] + "••••"
    return text[:len(KEY_PREFIX) + 4] + "••••"


class KeyStore:
    """线程安全的 API Key 仓库，JSON 文件持久化。"""

    def __init__(self, path=None):
        from sinai_nn.paths import project_path
        self.path = path or project_path(*KEY_FILE.split("/"))
        self._lock = threading.Lock()
        self._records = []
        self._creates = {}  # ip -> [(timestamp), ...]
        self._load()

    # ---------- 持久化 ----------
    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            records = data.get("keys", []) if isinstance(data, dict) else []
            self._records = [r for r in records if isinstance(r, dict)
                             and r.get("hash") and r.get("name")]
        except (OSError, ValueError):
            self._records = []

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({"keys": self._records}, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    # ---------- 校验 ----------
    def is_valid(self, plain):
        """明文 Key 是否有效（存在且未撤销）。"""
        if not plain:
            return False
        digest = _hash_key(plain.strip())
        with self._lock:
            for record in self._records:
                if hmac.compare_digest(record["hash"], digest) and not record.get("revoked"):
                    record["last_used"] = int(time.time())
                    # 命中即回写：把最后使用时间落盘，方便页面展示活跃度
                    self._save()
                    return True
        return False

    # ---------- 创建 ----------
    def _prune_creates(self, now):
        cutoff = now - CREATE_WINDOW
        for ip, stamps in list(self._creates.items()):
            fresh = [t for t in stamps if t > cutoff]
            if fresh:
                self._creates[ip] = fresh
            else:
                del self._creates[ip]

    def allow_create(self, ip, now=None):
        """限流预检：返回 (是否允许, 原因)。"""
        now = now if now is not None else time.time()
        with self._lock:
            self._prune_creates(now)
            if len(self._records) >= MAX_KEYS:
                return False, f"Key 数量已达上限 {MAX_KEYS}"
            stamps = self._creates.get(ip, [])
            if len(stamps) >= CREATE_LIMIT:
                return False, f"创建太频繁，请 {CREATE_WINDOW:.0f} 秒后再试"
        return True, ""

    def create(self, name, ip="local", note="", owner=""):
        """创建一个 Key，返回 (明文, 记录)；明文只在此刻返回。

        owner 为归属账号；留空表示匿名/主 token 创建（兼容旧行为）。
        """
        name = (name or "").strip()
        if not name or len(name) > NAME_MAX:
            raise ValueError(f"名称需为 1~{NAME_MAX} 个字符")
        now = time.time()
        allowed, reason = self.allow_create(ip, now)
        if not allowed:
            raise PermissionError(reason)
        plain = KEY_PREFIX + secrets.token_urlsafe(24)
        record = {
            "name": name,
            "hash": _hash_key(plain),
            "prefix": plain[:len(KEY_PREFIX) + 4],
            "masked": _mask(plain),
            "created": int(now),
            "last_used": 0,
            "revoked": False,
            "note": (note or "")[:100],
            "created_by": ip,
            "owner": str(owner or ""),
        }
        with self._lock:
            self._records.append(record)
            self._save()
            self._creates.setdefault(ip, []).append(now)
        return plain, dict(record)

    # ---------- 列表 / 撤销 ----------
    def list_keys(self, owner=None):
        """脱敏列表，绝不返回 hash 或明文。

        owner 不为 None 时只看该账号的 Key；None 看全部（管理员）。
        """
        with self._lock:
            rows = [r for r in self._records
                    if owner is None or r.get("owner", "") == owner]
            return [{k: r.get(k) for k in
                     ("name", "masked", "created", "last_used", "revoked", "note", "owner")}
                    for r in rows]

    def revoke(self, name, owner=None):
        """按名称撤销，返回是否命中；owner 不为 None 时限定归属。"""
        name = (name or "").strip()
        with self._lock:
            for record in self._records:
                if (record["name"] == name and not record.get("revoked")
                        and (owner is None or record.get("owner", "") == owner)):
                    record["revoked"] = True
                    self._save()
                    return True
        return False

    def owner_of(self, plain):
        """明文 Key 对应的归属账号；无效返回 None。"""
        if not plain:
            return None
        digest = _hash_key(plain.strip())
        with self._lock:
            for record in self._records:
                if hmac.compare_digest(record["hash"], digest) and not record.get("revoked"):
                    return record.get("owner", "")
        return None

    def count_active(self, owner=None):
        with self._lock:
            return sum(1 for r in self._records
                       if not r.get("revoked")
                       and (owner is None or r.get("owner", "") == owner))
