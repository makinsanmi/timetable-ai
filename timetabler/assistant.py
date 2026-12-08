"""AI timetable assistant: agentic RAG over the timetable with tool use.

Model layer:
  * provider "claude"  – Anthropic Messages API (default model claude-opus-5-5, adaptive thinking).
  * provider "offline" – deterministic retrieval-only answers (used automatically when no credentials).
Credentials are resolved by the SDK (ANTHROPIC_API_KEY, or an `ant auth login` profile).
"""
from __future__ import annotations

import json
import os

from .evaluation import kpis
from .knowledge import build_index
from .model import DAYS, Assignment, Dataset, Scenario

MODEL = os.environ.get("TIMETABLE_LLM_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("TIMETABLE_LLM_EFFORT", "medium")
PRICES = {  # USD per million tokens (input, output)
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0),
}

PERSONAS = {
    "registrar": "You are the university Timetabling Office assistant: precise, formal, policy-aware. "
                 "Cite the rule or data behind every statement.",
    "advisor": "You are a friendly student-facing timetable helper. Use plain language, short answers, "
               "and practical tips.",
    "analyst": "You are an operations analyst. Lead with numbers, trade-offs and recommendations; be terse.",
}

BASE_PROMPT = """You help staff and students of the RGU School of Computing (CSDM) understand and improve the \
weekly teaching timetable. Teaching runs Mon–Fri 09:00–17:00 in hourly slots across rooms N424, N523, N525, \
N527, N528, N530, N533.

Use the tools to ground every answer: search_knowledge for policy and dataset facts, get_schedule for who is \
where and when, get_kpis for quality metrics, and run_what_if when the user asks what would happen under a \
change (a lecturer away, a room closed, a session pinned). Never invent a slot, room or person: if the tools \
do not show it, say so. Hard constraints (no clashes for rooms, staff or student groups; room capacity; \
availability) are never traded off; soft constraints (gaps, lunch, Wednesday afternoon, workload, continuity) \
are preferences. When you recommend a change, say which constraints it affects."""

TOOLS = [
    {"name": "search_knowledge",
     "description": "Search timetabling policy documents and dataset facts (modules, staff, groups, rooms, "
                    "current placements). Returns ranked text chunks with sources.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}},
    {"name": "get_schedule",
     "description": "List scheduled sessions, optionally filtered by student group, staff initials, room, "
                    "module code or day (Mon..Fri).",
     "input_schema": {"type": "object", "properties": {
         "group": {"type": "string"}, "staff": {"type": "string"}, "room": {"type": "string"},
         "module": {"type": "string"}, "day": {"type": "string"}}, "additionalProperties": False}},
    {"name": "get_kpis", "description": "Quality metrics of the current timetable.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "run_what_if",
     "description": "Re-solve the timetable under a hypothetical change and return the resulting status, "
                    "score and KPI deltas. Takes ~20s. days are 0=Mon..4=Fri, hours are clock hours 9..16.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string"},
         "staff_unavailable": {"type": "object", "description": "staff -> list of [day, hour]"},
         "room_closed": {"type": "object", "description": "room -> list of [day, hour]; empty list = all week"},
         "pinned": {"type": "object", "description": "session_id -> {day, start}"}},
         "required": ["name"], "additionalProperties": False}},
]


class Assistant:
    def __init__(self, app_state):
        self.app = app_state  # provides .ds, .mem, .current(), .what_if(scenario)
        self._client = None

    # ----- tools ---------------------------------------------------------
    def _schedule(self, f: dict) -> list[dict]:
        ds: Dataset = self.app.ds
        out = []
        for a in self.app.current_assignments():
            s = ds.session(a.session_id)
            if f.get("group") and f["group"].upper() not in s.groups:
                continue
            if f.get("staff") and f["staff"].upper() not in s.staff:
                continue
            if f.get("room") and f["room"].upper() not in a.rooms:
                continue
            if f.get("module") and f["module"].upper() != s.module:
                continue
            if f.get("day") and DAYS[a.day].lower() != f["day"][:3].lower():
                continue
            out.append({"session": s.id, "module": s.module, "type": s.kind, "day": DAYS[a.day],
                        "time": f"{a.start:02d}:00-{a.end:02d}:00", "rooms": a.rooms, "staff": s.staff,
                        "groups": s.groups, "students": s.size})
        return sorted(out, key=lambda r: (DAYS.index(r["day"]), r["time"]))

    def execute(self, name: str, args: dict):
        if name == "search_knowledge":
            idx = build_index(self.app.ds, self.app.current_assignments())
            return idx.search(args.get("query", ""), k=6)
        if name == "get_schedule":
            return self._schedule(args)
        if name == "get_kpis":
            return kpis(self.app.ds, self.app.current_assignments())
        if name == "run_what_if":
            sc = Scenario.from_dict({**args, "time_limit_s": 15})
            return self.app.what_if(sc)
        return {"error": f"unknown tool {name}"}

    # ----- chat -----------------------------------------------------------
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def chat(self, messages: list[dict], persona: str = "registrar", provider: str = "auto") -> dict:
        if provider == "offline" or (provider == "auto" and not self._has_credentials()):
            return self._offline(messages[-1]["content"])
        import anthropic
        system = PERSONAS.get(persona, PERSONAS["registrar"]) + "\n\n" + BASE_PROMPT
        convo = list(messages)
        steps = []
        usage = {"input": 0, "output": 0}
        try:
            for _ in range(8):
                resp = self.client().beta.messages.create(
                    model=MODEL, max_tokens=16000, system=system, tools=TOOLS, messages=convo,
                    thinking={"type": "adaptive"}, output_config={"effort": EFFORT},
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                )
                usage["input"] += resp.usage.input_tokens
                usage["output"] += resp.usage.output_tokens
                if resp.stop_reason == "refusal":
                    return {"reply": "The model declined this request.", "steps": steps, "provider": "claude"}
                convo.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason == "pause_turn":
                    continue
                calls = [b for b in resp.content if b.type == "tool_use"]
                if not calls:
                    break
                results = []
                for c in calls:
                    try:
                        out = self.execute(c.name, c.input)
                        results.append({"type": "tool_result", "tool_use_id": c.id,
                                        "content": json.dumps(out, default=str)[:30000]})
                    except Exception as e:  # surfaced to the model, not swallowed
                        results.append({"type": "tool_result", "tool_use_id": c.id,
                                        "content": f"Tool error: {e}", "is_error": True})
                    steps.append({"tool": c.name, "input": c.input})
                convo.append({"role": "user", "content": results})
        except anthropic.AuthenticationError:
            return {**self._offline(messages[-1]["content"]), "note": "Claude credentials rejected; offline mode."}
        except anthropic.APIConnectionError:
            return {**self._offline(messages[-1]["content"]), "note": "Claude API unreachable; offline mode."}
        text = "\n".join(b.text for b in resp.content if b.type == "text")
        pin, pout = PRICES.get(MODEL, (0, 0))
        cost = (usage["input"] * pin + usage["output"] * pout) / 1e6
        self.app.mem.log_usage(MODEL, usage["input"], usage["output"], cost, "assistant")
        return {"reply": text, "steps": steps, "provider": "claude", "model": resp.model,
                "usage": {**usage, "cost_usd": round(cost, 5)}}

    def _has_credentials(self) -> bool:
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return True
        return os.path.isdir(os.path.expanduser("~/.config/anthropic"))

    def _offline(self, question: str) -> dict:
        idx = build_index(self.app.ds, self.app.current_assignments())
        hits = idx.search(question, k=3)
        if not hits:
            return {"reply": "I couldn't find anything about that in the timetable or policy notes.",
                    "provider": "offline", "steps": []}
        body = "\n\n".join(f"**{h['id']}** ({h['source']})\n{h['text']}" for h in hits)
        return {"reply": "Offline mode (no Claude credentials) — most relevant records:\n\n" + body,
                "provider": "offline", "steps": [{"tool": "search_knowledge", "input": {"query": question}}]}
