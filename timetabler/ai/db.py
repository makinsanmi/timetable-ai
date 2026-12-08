"""Application database (users, settings, plugin state, token usage, feedback, traces).

LangGraph's own persistence (conversation checkpoints + long-term memory store) lives in
`data/langgraph.db`, managed by `timetabler.ai.memory`.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DB = ROOT / "data" / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  username TEXT PRIMARY KEY, display_name TEXT, role TEXT, salt TEXT, pw_hash TEXT,
  profile TEXT DEFAULT '{}', created REAL);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT, updated REAL, updated_by TEXT);
CREATE TABLE IF NOT EXISTS usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, username TEXT, thread_id TEXT, provider TEXT, model TEXT,
  purpose TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, username TEXT, thread_id TEXT, message_id TEXT,
  rating INTEGER, comment TEXT, question TEXT, answer TEXT, tools TEXT, model TEXT, persona TEXT,
  processed INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS traces (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, username TEXT, thread_id TEXT, run_id TEXT, node TEXT,
  ms REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS guard_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, username TEXT, stage TEXT, verdict TEXT, reason TEXT,
  excerpt TEXT);
CREATE TABLE IF NOT EXISTS login_failures (username TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS answer_meta (message_id TEXT PRIMARY KEY, thread_id TEXT, ts REAL, meta TEXT);
CREATE TABLE IF NOT EXISTS threads (thread_id TEXT PRIMARY KEY, username TEXT, title TEXT, created REAL,
  updated REAL);
CREATE TABLE IF NOT EXISTS knowledge_sources (
  name TEXT PRIMARY KEY, fetched REAL, ok INTEGER, n_chunks INTEGER, detail TEXT);
"""


class AppDB:
    def __init__(self, path: str | Path = APP_DB):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def x(self, sql: str, args=()):
        with self._lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def q(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ---- settings (developer-controlled, JSON values) ---------------------
    def get_setting(self, key: str, default=None):
        r = self.q("SELECT value FROM settings WHERE key=?", (key,))
        return json.loads(r[0]["value"]) if r else default

    def set_setting(self, key: str, value, by: str = "system"):
        self.x("INSERT OR REPLACE INTO settings VALUES (?,?,?,?)", (key, json.dumps(value), time.time(), by))

    # ---- usage ------------------------------------------------------------
    def log_usage(self, username, thread_id, provider, model, purpose, inp, out, cost):
        self.x("INSERT INTO usage (ts,username,thread_id,provider,model,purpose,input_tokens,output_tokens,cost_usd)"
               " VALUES (?,?,?,?,?,?,?,?,?)", (time.time(), username, thread_id, provider, model, purpose,
                                              int(inp), int(out), float(cost)))

    def usage_rows(self, username: str | None = None, since: float = 0.0):
        if username:
            return self.q("SELECT * FROM usage WHERE username=? AND ts>? ORDER BY ts", (username, since))
        return self.q("SELECT * FROM usage WHERE ts>? ORDER BY ts", (since,))

    # ---- traces -----------------------------------------------------------
    def trace(self, username, thread_id, run_id, node, ms, detail=None):
        self.x("INSERT INTO traces (ts,username,thread_id,run_id,node,ms,detail) VALUES (?,?,?,?,?,?,?)",
               (time.time(), username, thread_id, run_id, node, ms, json.dumps(detail, default=str)[:4000]))

    def guard_event(self, username, stage, verdict, reason, excerpt):
        self.x("INSERT INTO guard_events (ts,username,stage,verdict,reason,excerpt) VALUES (?,?,?,?,?,?)",
               (time.time(), username, stage, verdict, reason, (excerpt or "")[:300]))
