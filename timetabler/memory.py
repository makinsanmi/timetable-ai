"""Memory architecture.

Short-term memory: `WorkingMemory` lives for one pipeline run / one chat session (in-process).
Long-term memory: SQLite (`data/memory.db`) holding runs, KPIs, decision/audit logs, user feedback and
learned soft-constraint weights. Swap the DSN for PostgreSQL in production (see docs/ARCHITECTURE.md).
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "memory.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created REAL, scenario TEXT, status TEXT, objective REAL,
  score REAL, kpis TEXT, weights TEXT, assignments TEXT, violations TEXT);
CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts REAL, agent TEXT, event TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts REAL, rating INTEGER, tags TEXT, comment TEXT);
CREATE TABLE IF NOT EXISTS learned_weights (
  key TEXT PRIMARY KEY, value REAL, updated REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS llm_usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, model TEXT, input_tokens INTEGER, output_tokens INTEGER,
  cost_usd REAL, purpose TEXT);
"""


@dataclass
class WorkingMemory:
    """Short-term, per-run scratchpad shared by agents."""
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    notes: list[dict] = field(default_factory=list)

    def note(self, agent: str, event: str, detail=None):
        self.notes.append({"ts": time.time(), "agent": agent, "event": event, "detail": detail})


class LongTermMemory:
    def __init__(self, path: str | Path = DB_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    # ---- runs ------------------------------------------------------------
    def save_run(self, run_id, scenario, status, objective, score, kpis, weights, assignments, violations):
        self.conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, time.time(), json.dumps(scenario), status, objective, score, json.dumps(kpis),
             json.dumps(weights), json.dumps(assignments), json.dumps(violations)))
        self.conn.commit()

    def runs(self, limit=20):
        rows = self.conn.execute(
            "SELECT id, created, scenario, status, objective, score, kpis FROM runs ORDER BY created DESC LIMIT ?",
            (limit,)).fetchall()
        return [{**dict(r), "scenario": json.loads(r["scenario"]), "kpis": json.loads(r["kpis"])} for r in rows]

    def run(self, run_id):
        r = self.conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for k in ("scenario", "kpis", "weights", "assignments", "violations"):
            d[k] = json.loads(d[k])
        return d

    def latest_run(self, status_ok=True):
        q = ("SELECT id FROM runs WHERE COALESCE(json_extract(scenario, '$.kind'), 'solve') "
             "NOT IN ('what_if', 'draft', 'rejected') "
             + ("AND status IN ('OPTIMAL','FEASIBLE') " if status_ok else "") + "ORDER BY created DESC LIMIT 1")
        r = self.conn.execute(q).fetchone()
        return self.run(r["id"]) if r else None

    def set_kind(self, run_id, kind):
        """draft -> solve (published) or rejected, after human review."""
        self.conn.execute("UPDATE runs SET scenario=json_set(scenario, '$.kind', ?), created=? WHERE id=?",
                          (kind, time.time(), run_id))
        self.conn.commit()

    # ---- audit -----------------------------------------------------------
    def log(self, run_id, agent, event, detail=None):
        self.conn.execute("INSERT INTO audit_log (run_id, ts, agent, event, detail) VALUES (?,?,?,?,?)",
                          (run_id, time.time(), agent, event, json.dumps(detail, default=str)))
        self.conn.commit()

    def audit_trail(self, run_id):
        rows = self.conn.execute("SELECT ts, agent, event, detail FROM audit_log WHERE run_id=? ORDER BY id",
                                 (run_id,)).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]

    # ---- feedback & learning -----------------------------------------------
    def add_feedback(self, run_id, rating, tags, comment=""):
        self.conn.execute("INSERT INTO feedback (run_id, ts, rating, tags, comment) VALUES (?,?,?,?,?)",
                          (run_id, time.time(), int(rating), json.dumps(tags), comment))
        self.conn.commit()

    def feedback(self, since=0.0):
        rows = self.conn.execute("SELECT * FROM feedback WHERE ts>? ORDER BY ts", (since,)).fetchall()
        return [{**dict(r), "tags": json.loads(r["tags"])} for r in rows]

    def learned_weights(self):
        return {r["key"]: r["value"] for r in self.conn.execute("SELECT key, value FROM learned_weights")}

    def set_weight(self, key, value, reason):
        self.conn.execute("INSERT OR REPLACE INTO learned_weights VALUES (?,?,?,?)", (key, value, time.time(), reason))
        self.conn.commit()

    def reset_weights(self):
        self.conn.execute("DELETE FROM learned_weights")
        self.conn.commit()

    # ---- LLM usage -------------------------------------------------------
    def log_usage(self, model, inp, out, cost, purpose):
        self.conn.execute("INSERT INTO llm_usage (ts, model, input_tokens, output_tokens, cost_usd, purpose) "
                          "VALUES (?,?,?,?,?,?)", (time.time(), model, inp, out, cost, purpose))
        self.conn.commit()

    def usage_summary(self):
        r = self.conn.execute("SELECT COUNT(*) n, COALESCE(SUM(input_tokens),0) i, COALESCE(SUM(output_tokens),0) o, "
                              "COALESCE(SUM(cost_usd),0) c FROM llm_usage").fetchone()
        return {"calls": r["n"], "input_tokens": r["i"], "output_tokens": r["o"], "cost_usd": round(r["c"], 4)}
