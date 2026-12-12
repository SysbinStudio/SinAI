"""开放平台账号系统：用户名 + 密码注册登录，会话用随机 token 维持。

设计要点：
- 密码不存明文，用 PBKDF2-HMAC-SHA256 加盐派生哈希（标准库，无第三方依赖）。
- 会话 token 用 secrets.token_urlsafe 生成，落盘以便服务重启后免重复登录；
  注销即删除。前缀 sess- 与 API Key（sk-sinai-）区分，鉴权时不会混淆。
- 第一个注册的用户自动成为管理员，等同主 token 权限（可看全部 Key 和用量）；
  之后注册的为普通用户，只管自己的 Key 和用量。
- 落盘 data/api_users.json（已 gitignore），线程锁保护并发读写。
- 只依赖标准库，传入自定义 path 即可离线测试。
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time

# 分离部署：账号文件可被挂载到共享目录（NFS/网盘/同步盘）。
# 设环境变量 SINAI_USERS_FILE 指定路径；设 SINAI_USERS_SHARED=1 让校验前
# 检测文件变动并重载，避免 PHP 端登录写入的会话被 Python 内存缓存挡住。
USERS_FILE_ENV = "SINAI_USERS_FILE"
USERS_SHARED_ENV = "SINAI_USERS_SHARED"

USER_FILE = "data/api_users.json"
SESSION_PREFIX = "sess-"
NAME_MIN = 3
NAME_MAX = 20
PASS_MIN = 6
PBKDF2_ROUNDS = 200000


def _hash_password(password, salt):
    return base64.b64encode(
        hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    ).decode("ascii")


class UserStore:
    """线程安全的账号仓库，JSON 文件持久化。"""

    def __init__(self, path=None, shared=None):
        from sinai_nn.paths import project_path
        env_path = os.environ.get(USERS_FILE_ENV, "").strip()
        self.path = path or (env_path if env_path else
                             project_path(*USER_FILE.split("/")))
        # shared=True：校验会话前检测账号文件 mtime，变化时重载（跨进程共享必需）
        if shared is None:
            shared = os.environ.get(USERS_SHARED_ENV, "").strip() in ("1", "true", "yes", "on")
        self.shared = bool(shared)
        self._lock = threading.Lock()
        self._users = []
        self._sessions = {}
        self._mtime = None
        self._load()

    # ---------- 持久化 ----------
    def _signature(self):
        """账号文件指纹；读不到时返回 None。"""
        try:
            st = os.stat(self.path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _reload_if_shared(self):
        """共享模式下，若账号文件被其它进程改动则重新载入（调用方需持锁）。"""
        if not self.shared:
            return
        sig = self._signature()
        if sig is not None and sig != self._mtime:
            self._load()

    def _load(self):
        self._mtime = self._signature()
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            self._users = [u for u in data.get("users", []) if isinstance(u, dict)
                           and u.get("username") and u.get("hash")]
            self._sessions = data.get("sessions", {}) if isinstance(
                data.get("sessions"), dict) else {}
        except (OSError, ValueError):
            self._users = []
            self._sessions = {}

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({"users": self._users, "sessions": self._sessions},
                      handle, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)
        self._mtime = self._signature()  # 同步指纹，避免自己写完后误触发重载

    # ---------- 校验 ----------
    @staticmethod
    def _valid_name(username):
        if not isinstance(username, str) or not (NAME_MIN <= len(username) <= NAME_MAX):
            return False
        return all(c.isalnum() or c in "_-" for c in username)

    def register(self, username, password):
        """注册并返回会话 token；用户名重复或格式不合法抛 ValueError。"""
        if not self._valid_name(username):
            raise ValueError(f"用户名需 {NAME_MIN}~{NAME_MAX} 位字母、数字、_ 或 -")
        if not isinstance(password, str) or len(password) < PASS_MIN:
            raise ValueError(f"密码至少 {PASS_MIN} 位")
        salt = secrets.token_bytes(16)
        record = {
            "username": username,
            "salt": base64.b64encode(salt).decode("ascii"),
            "hash": _hash_password(password, salt),
            "created": int(time.time()),
            "is_admin": not self._users,  # 首个用户即管理员
        }
        with self._lock:
            self._reload_if_shared()
            if any(u["username"] == username for u in self._users):
                raise ValueError("用户名已存在")
            self._users.append(record)
            session = self._new_session_locked(username)
            self._save()
        return session, self.public_of(username)

    def login(self, username, password):
        """校验账号密码，成功返回 (session, 用户信息)，失败返回 (None, None)。"""
        if not isinstance(username, str) or not isinstance(password, str):
            return None, None
        with self._lock:
            self._reload_if_shared()
            record = next((u for u in self._users if u["username"] == username), None)
            if record is None:
                return None, None
            salt = base64.b64decode(record["salt"])
            supplied = _hash_password(password, salt)
            if not hmac.compare_digest(supplied, record["hash"]):
                return None, None
            session = self._new_session_locked(username)
            self._save()
        return session, self.public_of(username)

    def _new_session_locked(self, username):
        token = SESSION_PREFIX + secrets.token_urlsafe(32)
        self._sessions[token] = username
        return token

    def username_for_session(self, token):
        if not token:
            return None
        with self._lock:
            self._reload_if_shared()
            return self._sessions.get(token)

    def logout(self, token):
        with self._lock:
            self._reload_if_shared()
            if token in self._sessions:
                del self._sessions[token]
                self._save()
                return True
        return False

    # ---------- 查询 ----------
    def public_of(self, username):
        with self._lock:
            self._reload_if_shared()
            record = next((u for u in self._users if u["username"] == username), None)
            if record is None:
                return None
            return {"username": record["username"],
                    "is_admin": bool(record.get("is_admin")),
                    "created": record.get("created", 0)}

    def is_admin(self, username):
        info = self.public_of(username)
        return bool(info and info["is_admin"])

    def count(self):
        with self._lock:
            return len(self._users)
