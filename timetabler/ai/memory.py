"""LangGraph memory.

Short-term memory: a SqliteSaver checkpointer keyed by thread_id holds each conversation's full state, so a
conversation survives page reloads and can pause/resume around human approvals.
Long-term memory: a SqliteStore holds
    ("users", <username>, "memories")  facts the user told the assistant ("I teach CM2015", "I prefer mornings")
    ("lessons", "global")              rules distilled from user feedback by the learning agent
Both live in data/langgraph.db.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from .db import ROOT

LG_DB = ROOT / "data" / "langgraph.db"


def _conn(path: str, autocommit: bool = False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path, check_same_thread=False, isolation_level=None if autocommit else "")


@lru_cache(maxsize=4)
def checkpointer(path: str = str(LG_DB)) -> SqliteSaver:
    cp = SqliteSaver(_conn(path))
    cp.setup()
    return cp


@lru_cache(maxsize=4)
def store(path: str = str(LG_DB)) -> SqliteStore:
    st = SqliteStore(_conn(path, autocommit=True))  # own connection; the store issues BEGIN/COMMIT itself
    st.setup()
    return st


def user_memories(st: SqliteStore, username: str, limit: int = 20) -> list[dict]:
    """The `limit` most recent facts, oldest first (fetch all, then sort: the store's order is arbitrary)."""
    items = st.search(("users", username, "memories"), limit=500)
    rows = [{"key": i.key, **i.value} for i in sorted(items, key=lambda i: i.value.get("ts", 0))]
    return rows[-limit:]


def add_user_memory(st: SqliteStore, username: str, text: str, source: str = "conversation",
                    topic: str | None = None):
    """With a topic, the fact is stored under that key, so 'prefers afternoons' replaces 'prefers mornings'."""
    existing = {m["text"].lower() for m in user_memories(st, username, 500)}
    if text.lower() in existing:
        return
    key = ("t_" + "".join(c for c in topic.lower() if c.isalnum() or c == "_")[:40]) if topic else uuid.uuid4().hex[:12]
    st.put(("users", username, "memories"), key, {"text": text, "ts": time.time(), "source": source,
                                                  "topic": topic})


def forget_user_memory(st: SqliteStore, username: str, key: str):
    st.delete(("users", username, "memories"), key)


def lessons(st: SqliteStore, status: str = "approved") -> list[dict]:
    """status: 'approved' (used in prompts), 'pending' (waiting for an admin) or 'all'."""
    items = st.search(("lessons", "global"), limit=100)
    rows = [{"key": i.key, **i.value} for i in sorted(items, key=lambda i: i.value.get("ts", 0))]
    return [r for r in rows if status == "all" or r.get("status", "approved") == status]


def add_lesson(st: SqliteStore, text: str, evidence: int, status: str = "approved"):
    st.put(("lessons", "global"), uuid.uuid4().hex[:12], {"text": text, "ts": time.time(), "evidence": evidence,
                                                          "status": status})


def approve_lesson(st: SqliteStore, key: str):
    item = st.get(("lessons", "global"), key)
    if item:
        st.put(("lessons", "global"), key, {**item.value, "status": "approved"})


def delete_lesson(st: SqliteStore, key: str):
    st.delete(("lessons", "global"), key)
