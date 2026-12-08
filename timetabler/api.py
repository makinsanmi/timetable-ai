"""FastAPI backend. Run:  uvicorn timetabler.api:app --reload  (serves the dashboard at /)."""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from .agents.pipeline import Agents, run_pipeline
from .assistant import PERSONAS, Assistant
from .bundle import make_bundle
from .evaluation import kpis, quality_score, verify
from .ingest import load_docx
from .knowledge import build_index
from .memory import LongTermMemory
from .model import DAYS, Assignment, Scenario

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("timetabler")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


class AppState:
    def __init__(self):
        self.ds = load_docx()
        self.mem = LongTermMemory()
        pref_file = ROOT / "data" / "preferences.json"
        self.prefs = json.loads(pref_file.read_text()).get("staff", {}) if pref_file.exists() else {}
        self.lock = threading.Lock()

    def current_run(self):
        return self.mem.latest_run()

    def current_assignments(self) -> list[Assignment]:
        r = self.current_run()
        return [Assignment(**a) for a in r["assignments"]] if r else []

    def solve(self, sc: Scenario) -> dict:
        with self.lock:
            st = run_pipeline(self.ds, self.mem, sc, self.prefs)
        return {"summary": st["summary"], "analysis": st.get("analysis"), "trace": st["trace"],
                "kpis": st.get("kpis", {}), "violations": st.get("violations", [])}

    def what_if(self, sc: Scenario) -> dict:
        sc.kind = "what_if"
        base = self.current_run()
        out = self.solve(sc)
        if base and out["kpis"]:
            out["kpi_delta"] = {k: round(v - base["kpis"].get(k, 0), 3) for k, v in out["kpis"].items()
                                if isinstance(v, (int, float)) and isinstance(base["kpis"].get(k), (int, float))}
            out["baseline_score"] = base["score"]
        return out


S = AppState()
assistant = Assistant(S)
app = FastAPI(title="Agentic University Timetabling", version="1.0")

# ---- minimal role-based auth: TIMETABLE_API_KEYS='key1:admin,key2:editor,key3:viewer' (unset = open dev mode)
_KEYS = dict(kv.split(":") for kv in os.environ.get("TIMETABLE_API_KEYS", "").split(",") if ":" in kv)
_RANK = {"viewer": 0, "editor": 1, "admin": 2}


def role(min_role: str):
    def dep(x_api_key: str | None = Header(default=None)):
        if not _KEYS:
            return "admin"
        r = _KEYS.get(x_api_key or "")
        if r is None or _RANK[r] < _RANK[min_role]:
            raise HTTPException(403, f"requires {min_role}")
        return r
    return dep


@app.middleware("http")
async def timing(request, call_next):
    t0 = time.time()
    resp = await call_next(request)
    log.info("%s %s %s %.0fms", request.method, request.url.path, resp.status_code, (time.time() - t0) * 1000)
    return resp


class ScenarioIn(BaseModel):
    name: str = "baseline"
    staff_unavailable: dict = {}
    room_closed: dict = {}
    group_unavailable: dict = {}
    pinned: dict = {}
    extra_rooms: list = []
    weights: dict = {}
    time_limit_s: float = 30.0


class MoveIn(BaseModel):
    session_id: str
    day: int
    start: int
    rooms: list[str]
    commit: bool = False


class FeedbackIn(BaseModel):
    run_id: str | None = None
    rating: int
    tags: list[str] = []
    comment: str = ""


class ChatIn(BaseModel):
    messages: list[dict]
    persona: str = "registrar"
    provider: str = "auto"


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "sessions": len(S.ds.sessions), "has_timetable": S.current_run() is not None}


@app.get("/api/dataset")
def dataset(_=Depends(role("viewer"))):
    return S.ds.to_dict() | {"groups": S.ds.groups, "staff": S.ds.staff, "days": DAYS}


@app.get("/api/bundle")
def bundle(_=Depends(role("viewer"))):
    return make_bundle(S.ds, S.mem, S.current_run()) | {"static": False}


@app.get("/api/timetable")
def timetable(run_id: str | None = None, _=Depends(role("viewer"))):
    r = S.mem.run(run_id) if run_id else S.current_run()
    if not r:
        raise HTTPException(404, "No timetable yet: POST /api/solve")
    return r


@app.post("/api/solve")
def solve_ep(sc: ScenarioIn, _=Depends(role("editor"))):
    return S.solve(Scenario.from_dict(sc.model_dump()))


@app.post("/api/what-if")
def what_if(sc: ScenarioIn, _=Depends(role("editor"))):
    return S.what_if(Scenario.from_dict(sc.model_dump()))


@app.post("/api/move")
def move(m: MoveIn, _=Depends(role("editor"))):
    """Interactive edit: validate a manual move against hard constraints; optionally commit as a new version."""
    base = S.current_run()
    if not base:
        raise HTTPException(404, "No timetable")
    a = [Assignment(**x) for x in base["assignments"]]
    for x in a:
        if x.session_id == m.session_id:
            x.day, x.start, x.rooms = m.day, m.start, m.rooms
    v = verify(S.ds, a, Scenario.from_dict(base["scenario"]))
    k = kpis(S.ds, a)
    out = {"violations": v, "kpis": k, "score": quality_score(k, v), "committed": False}
    if m.commit and not v:
        import uuid
        rid = uuid.uuid4().hex[:10]
        S.mem.save_run(rid, {**base["scenario"], "name": f"manual edit of {base['id']}"}, "FEASIBLE",
                       None, out["score"], k, base["weights"], [x.__dict__ for x in a], [])
        S.mem.log(rid, "user", "manual_move", m.model_dump())
        out.update(committed=True, run_id=rid)
    return out


@app.get("/api/runs")
def runs(_=Depends(role("viewer"))):
    return S.mem.runs()


@app.get("/api/runs/{run_id}/audit")
def audit(run_id: str, _=Depends(role("viewer"))):
    return S.mem.audit_trail(run_id)


@app.post("/api/feedback")
def feedback(f: FeedbackIn, _=Depends(role("viewer"))):
    rid = f.run_id or (S.current_run() or {}).get("id")
    S.mem.add_feedback(rid, f.rating, f.tags, f.comment)
    return {"ok": True}


@app.post("/api/learn")
def learn(_=Depends(role("admin"))):
    return {"changes": Agents(S.ds, S.mem, S.prefs).learn_from_feedback(), "weights": S.mem.learned_weights()}


@app.post("/api/learn/reset")
def learn_reset(_=Depends(role("admin"))):
    S.mem.reset_weights()
    return {"ok": True}


@app.post("/api/chat")
def chat(c: ChatIn, _=Depends(role("viewer"))):
    return assistant.chat(c.messages, c.persona, c.provider)


@app.get("/api/personas")
def personas():
    return list(PERSONAS)


@app.get("/api/knowledge/search")
def ksearch(q: str, _=Depends(role("viewer"))):
    return build_index(S.ds, S.current_assignments()).search(q)


@app.get("/api/usage")
def usage(_=Depends(role("admin"))):
    return S.mem.usage_summary()


@app.get("/api/export.csv", response_class=PlainTextResponse)
def export_csv(_=Depends(role("viewer"))):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["session", "module", "type", "day", "start", "end", "rooms", "staff", "groups", "students"])
    for a in sorted(S.current_assignments(), key=lambda a: (a.day, a.start)):
        s = S.ds.session(a.session_id)
        w.writerow([s.id, s.module, s.kind, DAYS[a.day], f"{a.start:02d}:00", f"{a.end:02d}:00",
                    "+".join(a.rooms), " ".join(s.staff), " ".join(s.groups), s.size])
    return buf.getvalue()
