"""Optional SQLite persistence. A row is one complete conversation revision."""

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone

from engine.session_state import SCHEMA_VERSION, SessionState

class SessionBusy(TimeoutError):
    """The selected conversation is still processing its previous turn."""


@dataclass
class SessionTurn:
    sid: str
    state: SessionState
    failed: bool = False
    changed: bool = False


class SessionStore:
    @contextmanager
    def turn(self, sid):
        """Serialize read/plan/commit without holding SQLite during model calls."""
        from hashlib import sha256
        from filelock import FileLock, Timeout
        if self.enabled:
            # One kernel lock per conversation, outside SQLite. A slow call
            # can no longer starve an unrelated thread sharing a hash bucket.
            folder = os.path.realpath(self.path) + ".locks"
            os.makedirs(folder, mode=0o700, exist_ok=True)
            name = sha256(sid.encode("utf-8")).hexdigest() + ".lock"
            lock = FileLock(os.path.join(folder, name), mode=0o600, fallback_to_soft=False)
            try:
                lock.acquire(timeout=self.wait_seconds)
            except Timeout as exc:
                raise SessionBusy("conversation busy") from exc
        else:
            with self._lock:
                lock = self._turn_locks.setdefault(sid, threading.RLock())
            if not lock.acquire(timeout=self.wait_seconds):
                raise SessionBusy("conversation busy")
        try:
            yield
        finally:
            lock.release()

    def __init__(self, path=None, enabled=True, *, wait_seconds=12.0):
        from weakref import WeakValueDictionary
        self._turn_locks = WeakValueDictionary()
        self.wait_seconds = wait_seconds
        self.path = path or os.environ.get("SESSION_DB") or ""
        # 未配置 DB 路径直接禁用：老测试与未设 SESSION_DB 的部署行为逐字不变，
        # 不产生任何连接异常。
        self.enabled = bool(enabled) and bool(self.path)
        self._lock = threading.Lock()
        self._states = {}
        self._init_error = None
        if self.enabled:
            try:
                d = os.path.dirname(os.path.abspath(self.path))
                if d and not os.path.isdir(d):
                    os.makedirs(d, exist_ok=True)
                with self._conn() as c:
                    c.execute("BEGIN IMMEDIATE")
                    c.execute(
                        "CREATE TABLE IF NOT EXISTS sessions ("
                        "sid TEXT PRIMARY KEY, last TEXT, focus TEXT, "
                        "history TEXT, updated_at TEXT)"
                    )
                    # Keep the original columns readable by older processes. Existing
                    # rows are version zero until their next successful turn.
                    columns = {row[1] for row in c.execute("PRAGMA table_info(sessions)")}
                    for column in ("schema_version", "revision"):
                        if column not in columns:
                            c.execute(
                                f"ALTER TABLE sessions ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0"
                            )
            except (OSError, sqlite3.Error, ValueError) as e:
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

    @staticmethod
    def _decode(row):
        def field(raw, default):
            try:
                value = json.loads(raw) if raw else default
            except (ValueError, TypeError):
                return default
            return value if isinstance(value, type(default)) else default

        return SessionState.restore(
            field(row[0], {}), field(row[1], []), field(row[2], []), row[3], row[4]
        )

    def _read(self, sid):
        # An I/O error must never be mistaken for an empty conversation.
        with self._lock, self._conn() as c:
            row = c.execute(
                "SELECT last,focus,history,schema_version,revision FROM sessions WHERE sid=?", (sid,)
            ).fetchone()
        return self._decode(row) if row else None

    def last_by_session(self):
        return {sid: state.last for sid, state in self._states.copy().items()}

    def current(self, sid, *, refresh=False):
        if self.enabled and (refresh or sid not in self._states):
            self._states[sid] = self._read(sid) or SessionState()
        return self._states.get(sid) or SessionState()

    @contextmanager
    def edit(self, sid):
        """Publish once, after the outer owner and optional durable write succeed."""
        with self.turn(sid):
            base = self.current(sid, refresh=True)
            draft = deepcopy(base)
            turn = SessionTurn(sid, draft)
            yield turn
            if turn.failed or (not turn.changed and draft == base):
                return
            # No references into the response or the caller's draft may escape.
            state = deepcopy(draft)
            state.revision = base.revision + 1
            if "result" in base.last and state.last.get("result") == base.last["result"]:
                state.last["result"] = base.last["result"]
            if self.enabled and not self.save(sid, state=state):
                raise RuntimeError("Session commit failed")
            self._states[sid] = state

    def save(self, sid, last=None, focus=None, history=None, *, state=None):
        """Legacy callers can still seed a complete row without a revision."""
        if not self.enabled or not sid:
            return False
        try:
            if state is None:
                with self.edit(str(sid)) as turn:
                    turn.changed = True
                    draft = turn.state
                    restored = SessionState.restore(last, focus, history)
                    draft.last, draft.focus, draft.history = (
                        restored.last,
                        restored.focus,
                        restored.history,
                    )
                return True
            fields = [
                json.dumps(x, ensure_ascii=False) for x in (state.last, state.focus, state.history)
            ]
            with self._lock, self._conn() as c:
                cursor = c.execute(
                    "INSERT INTO sessions(sid,last,focus,history,updated_at,schema_version,revision) "
                    "VALUES(?,?,?,?,?,?,?) ON CONFLICT(sid) DO UPDATE SET "
                    "last=excluded.last, focus=excluded.focus, history=excluded.history, "
                    "updated_at=excluded.updated_at, schema_version=excluded.schema_version, "
                    "revision=excluded.revision WHERE sessions.revision=excluded.revision-1",
                    (
                        str(sid),
                        *fields,
                        datetime.now(timezone.utc).isoformat(),
                        SCHEMA_VERSION,
                        state.revision,
                    ),
                )
                return cursor.rowcount == 1
        except (sqlite3.Error, TypeError, ValueError, RuntimeError):
            return False

    @staticmethod
    def _legacy(state):
        return {"last": state.last, "focus": state.focus, "history": state.history}

    def load(self, sid):
        if not self.enabled or not sid:
            return None
        state = self._read(str(sid))
        return self._legacy(state) if state else None

    def load_all(self):
        if not self.enabled:
            return {}
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT sid,last,focus,history,schema_version,revision FROM sessions"
            ).fetchall()
        return {sid: self._legacy(self._decode(row)) for sid, *row in rows}
