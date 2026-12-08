"""One JSON bundle with everything the dashboard renders (used by /api/bundle and `cli export`)."""
from __future__ import annotations

from dataclasses import asdict

from .model import DAYS


def make_bundle(ds, mem, run: dict | None) -> dict:
    audit = mem.audit_trail(run["id"]) if run else []
    penalties, analysis = {}, {}
    for e in audit:
        if e["event"] == "weighted_solve":
            penalties = e["detail"].get("penalties", {})
        if e["event"] == "analysis":
            analysis = e["detail"]
    return {
        "days": DAYS,
        "rooms": [asdict(r) for r in ds.rooms],
        "sessions": [asdict(s) for s in ds.sessions],
        "issues": [i.to_dict() for i in ds.issues],
        "run": None if not run else {k: run[k] for k in ("id", "created", "status", "objective", "score", "kpis",
                                                         "weights", "assignments", "violations", "scenario")},
        "penalties": penalties,
        "analysis": analysis,
        "audit": audit,
        "runs": [{k: r[k] for k in ("id", "created", "status", "score")} | {"name": r["scenario"].get("name")}
                 for r in mem.runs(10)],
    }
