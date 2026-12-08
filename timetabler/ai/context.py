"""Shared application context: dataset, solver memory, app DB, knowledge base, LLM factory and usage tracking."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from ..agents.pipeline import run_pipeline
from ..ingest import DEFAULT_PATH, load_docx
from ..memory import LongTermMemory
from ..model import Assignment, Scenario
from .db import ROOT, AppDB
from .llm import DEFAULT_MODEL, LLMSettings, build_chat_model, cost_of, model_info, usage_of
from .prompts import DEFAULT_SYSTEM_PROMPT
from .rag import KnowledgeBase, timetable_documents
from langchain_core.documents import Document

DEFAULT_DEV_SETTINGS = {
    "llm": LLMSettings().to_dict(),
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
    "allowed_tools": None,          # None = every installed tool allowed
    "guard_llm": False,             # extra LLM classifier in the security guard
    "rag": {"k": 5, "max_rewrites": 1, "embeddings": "lsa"},
    "langsmith": {"enabled": False, "project": "rgu-timetable"},
    "max_tool_rounds": 6,
}


class AppContext:
    def __init__(self, dataset_path: str | Path = DEFAULT_PATH, app_db: AppDB | None = None,
                 solver_db: str | Path | None = None):
        self.ds = load_docx(dataset_path)
        self.db = app_db or AppDB()
        self.solver_mem = LongTermMemory(solver_db) if solver_db else LongTermMemory()
        pref_file = ROOT / "data" / "preferences.json"
        self.prefs = json.loads(pref_file.read_text()).get("staff", {}) if pref_file.exists() else {}
        self.kb = KnowledgeBase()
        self._seed_snapshot()

    # ---------------------------------------------------------------- settings
    def dev(self, key: str):
        return self.db.get_setting(key, DEFAULT_DEV_SETTINGS.get(key))

    def llm_settings(self, override: dict | None = None) -> LLMSettings:
        return LLMSettings.from_dict({**self.dev("llm"), **(override or {})})

    def chat_model(self, override: dict | None = None):
        self.apply_observability()
        return build_chat_model(self.llm_settings(override))

    def apply_observability(self):
        ls = self.dev("langsmith") or {}
        on = bool(ls.get("enabled")) and bool(os.environ.get("LANGSMITH_API_KEY"))
        os.environ["LANGSMITH_TRACING"] = "true" if on else "false"
        if on:
            os.environ["LANGSMITH_PROJECT"] = ls.get("project", "rgu-timetable")

    def tracker(self, username: str, thread_id: str, model: str | None = None):
        model = model or self.llm_settings().model

        def track(msg, purpose: str):
            inp, out = usage_of(msg)
            self.db.log_usage(username, thread_id, model_info(model)["provider"], model, purpose, inp, out,
                              cost_of(model, inp, out))
        return track

    # ---------------------------------------------------------------- timetable
    def _seed_snapshot(self):
        snap = ROOT / "web" / "timetable.json"
        if self.solver_mem.latest_run() or not snap.exists():
            return
        run = json.loads(snap.read_text())["run"]
        self.solver_mem.save_run(run["id"], run["scenario"], run["status"], run["objective"], run["score"],
                                 run["kpis"], run["weights"], run["assignments"], [])
        self.solver_mem.log(run["id"], "coordinator", "seeded_from_snapshot", {"source": "web/timetable.json"})

    def current_run(self):
        return self.solver_mem.latest_run()

    def assignments(self) -> list[Assignment]:
        r = self.current_run()
        return [Assignment(**a) for a in r["assignments"]] if r else []

    def what_if(self, sc: Scenario) -> dict:
        sc.kind = "what_if"
        base = self.current_run()
        st = run_pipeline(self.ds, self.solver_mem, sc, self.prefs)
        out = {"summary": st["summary"], "kpis": st.get("kpis", {})}
        if base and out["kpis"]:
            out["kpi_delta"] = {k: round(v - base["kpis"].get(k, 0), 3) for k, v in out["kpis"].items()
                                if isinstance(v, (int, float)) and isinstance(base["kpis"].get(k), (int, float))}
            out["baseline_score"] = base["score"]
        return out

    def commit_assignments(self, assignments: list[Assignment], note: str, by: str, approval: dict | None = None) -> str:
        """Writes a new live version. Only the human-approval path may call this (it passes the decision)."""
        from ..evaluation import kpis, quality_score
        if not (isinstance(approval, dict) and approval.get("approved")):
            raise PermissionError("timetable changes need a human approval")
        base = self.current_run()
        k = kpis(self.ds, assignments)
        rid = uuid.uuid4().hex[:10]
        self.solver_mem.save_run(rid, {**base["scenario"], "name": note, "kind": "solve"}, "FEASIBLE", None,
                                 quality_score(k, []), k, base["weights"], [a.__dict__ for a in assignments], [])
        self.solver_mem.log(rid, by, "human_approved_change", {"note": note, "approved_by": by})
        return rid

    # ---------------------------------------------------------------- knowledge
    def external_docs(self) -> list[Document]:
        docs = self.db.get_setting("external_docs", []) or []
        return [Document(d["text"], metadata={"id": d["id"], "source": d["source"]}) for d in docs]

    def knowledge_base(self) -> KnowledgeBase:
        kind = (self.dev("rag") or {}).get("embeddings", "lsa")
        if kind != self.kb.embeddings_kind:
            self.kb = KnowledgeBase(kind)
        return self.kb.build(timetable_documents(self.ds, self.assignments()) + self.external_docs())

    def new_thread_id(self) -> str:
        return f"t-{int(time.time())}-{uuid.uuid4().hex[:6]}"
