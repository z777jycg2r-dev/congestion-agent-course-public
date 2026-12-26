# -*- coding: utf-8 -*-
"""会话状态持久化（标准库 sqlite3，零新增依赖）。

2026-12-15 依 GPT 架构评审引入，替代"900 秒过期的内存状态"：
一轮对话的所选道路、生效参数、最近 result_id、对话历史按 sid 落盘，
进程重启 / 刷新 / 切会话再切回都能成套恢复（GPT 要的"选路→补日期不丢路"）。

设计取舍（严格判断，不盲从 GPT 直接用 LangGraph）：
  · LangGraph SQLite checkpointer 方向对，但线上 PythonAnywhere 的 requirements
    只有 h5py/numpy，引入新依赖需用户本人 pip install，答辩临近风险大。
    这里用标准库 sqlite3 实现等价的"会话快照持久化"，当前环境即可交付。
  · 纯可选：DB 不可用时所有方法静默降级为 no-op，主流程不受影响。
  · 不存任何原始报文/密钥：只存已算好的 last/focus/history 结构。
"""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager


_turn_locks = [threading.RLock() for _ in range(256)]


class SessionStore:
    @contextmanager
    def turn(self, sid):
        """Serialize read/plan/commit without holding SQLite during model calls."""
        import zlib
        bucket = zlib.crc32(sid.encode()) % len(_turn_locks)
        with _turn_locks[bucket]:
            if not self.enabled or os.name != "posix":
                yield
                return
            import fcntl
            folder = os.path.abspath(self.path) + ".locks"
            os.makedirs(folder, mode=0o700, exist_ok=True)
            with open(os.path.join(folder, str(bucket)), "a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                yield

    def __init__(self, path=None, enabled=True):
        self.path = path or os.environ.get("SESSION_DB") or ""
        # 未配置 DB 路径直接禁用：老测试与未设 SESSION_DB 的部署行为逐字不变，
        # 不产生任何连接异常。
        self.enabled = bool(enabled) and bool(self.path)
        self._lock = threading.Lock()
        self._init_error = None
        if self.enabled:
            try:
                d = os.path.dirname(os.path.abspath(self.path))
                if d and not os.path.isdir(d):
                    os.makedirs(d, exist_ok=True)
                with self._conn() as c:
                    c.execute(
                        "CREATE TABLE IF NOT EXISTS sessions ("
                        "sid TEXT PRIMARY KEY, last TEXT, focus TEXT, "
                        "history TEXT, updated_at TEXT)")
            except Exception as e:
                self._init_error = str(e)
                self.enabled = False

    @contextmanager
    def _conn(self):
        """连接上下文：退出时既提交事务又关闭句柄。

        2026-12-21 修复：sqlite3 原生 `with conn as c` 只 commit 不 close，
        旧实现 `with self._conn() as c` 每次调用泄漏一个连接，Windows 下
        GC 不及时导致临时库文件被占用（pytest 8×PermissionError 的根因）。
        """
        c = sqlite3.connect(self.path, timeout=5)
        try:
            with c:
                yield c
        finally:
            c.close()

    def save(self, sid, last=None, focus=None, history=None):
        if not self.enabled or not sid:
            return False
        try:
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc).isoformat()
            with self._lock, self._conn() as c:
                c.execute(
                    "INSERT INTO sessions(sid,last,focus,history,updated_at) VALUES(?,?,?,?,?) "
                    "ON CONFLICT(sid) DO UPDATE SET last=excluded.last, focus=excluded.focus, "
                    "history=excluded.history, updated_at=excluded.updated_at",
                    (str(sid),
                     json.dumps(last or {}, ensure_ascii=False),
                     json.dumps(focus or [], ensure_ascii=False),
                     json.dumps(history or [], ensure_ascii=False),
                     now))
            return True
        except Exception:
            return False

    def load(self, sid):
        if not self.enabled or not sid:
            return None
        try:
            with self._lock, self._conn() as c:
                row = c.execute(
                    "SELECT last,focus,history FROM sessions WHERE sid=?",
                    (str(sid),)).fetchone()
            if not row:
                return None
            def _j(x, default):
                try:
                    return json.loads(x) if x else default
                except Exception:
                    return default
            return {"last": _j(row[0], {}), "focus": _j(row[1], []),
                    "history": _j(row[2], [])}
        except Exception:
            return None

    def load_all(self):
        if not self.enabled:
            return {}
        try:
            with self._lock, self._conn() as c:
                rows = c.execute("SELECT sid,last,focus,history FROM sessions").fetchall()
            out = {}
            for sid, last, focus, history in rows:
                def _j(x, default):
                    try:
                        return json.loads(x) if x else default
                    except Exception:
                        return default
                out[sid] = {"last": _j(last, {}), "focus": _j(focus, []),
                            "history": _j(history, [])}
            return out
        except Exception:
            return {}
