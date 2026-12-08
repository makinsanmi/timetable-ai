"""The seven scheduling agents, orchestrated with LangGraph.

  coordinator ─► audit_data ─► constraint_analysis ─┬─► (blocked) ─► report
                                                   └─► learning_recall ─► scheduling ─► optimization
  optimization ─► evaluation ─┬─► optimization (retry with more time, max 2)
                              └─► audit_decisions ─► learning_record ─► explain (LLM) ─► human_review ─► report ─► END

The agents that build and check the timetable are deterministic (OR-Tools CP-SAT + an independent verifier), so
the timetable never depends on model output. The LLM *reasons about* the result in `explain` (executive summary,
risks, trade-offs), and `human_review` pauses the graph with interrupt() so a person approves the new version
before it goes live (Human-in-the-Loop). Without an LLM or review the graph still runs end to end (CLI, tests).
"""
from __future__ import annotations

from collections import defaultdict

from ..evaluation import kpis, quality_score, verify
from ..memory import LongTermMemory, WorkingMemory
from ..model import DAYS, HOURS, Dataset, Scenario
from ..solver import DEFAULT_WEIGHTS, solve
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

FEEDBACK_TAG_TO_WEIGHT = {
    "gaps": "student_gap", "lunch": "lunch_clash", "wednesday": "wed_afternoon", "late": "late_finish",
    "early": "early_start", "staff_overload": "staff_overload", "student_overload": "group_overload",
    "continuity": "practical_before_lecture", "room_fit": "room_waste", "preferences": "staff_preference",
}


class Agents:
    def __init__(self, ds: Dataset, mem: LongTermMemory, preferences: dict | None = None, llm_call=None):
        self.ds, self.mem, self.prefs, self.llm_call = ds, mem, preferences or {}, llm_call

    # ------------------------------------------------------------------ 1
    def coordinator(self, st):
        wm: WorkingMemory = st["wm"]
        wm.note("coordinator", "start", {"scenario": st["scenario"].name})
        self.mem.log(wm.run_id, "coordinator", "pipeline_started", st["scenario"].to_dict())
        return {"attempt": 0}

    # ------------------------------------------------------------------ 6a (Audit: input data)
    def audit_data(self, st):
        issues = [i.to_dict() for i in self.ds.issues]
        self.mem.log(st["wm"].run_id, "audit", "data_quality", issues)
        return {"data_issues": issues}

    # ------------------------------------------------------------------ 2
    def constraint_analysis(self, st):
        """Cheap necessary-condition checks before invoking the solver."""
        sc: Scenario = st["scenario"]
        week = len(DAYS) * len(HOURS)
        findings, blocking = [], []
        load = defaultdict(int)
        for s in self.ds.sessions:
            for p in s.staff:
                load[("staff", p)] += s.duration
            for g in s.groups:
                load[("group", g)] += s.duration
        for (kind, who), h in sorted(load.items(), key=lambda x: -x[1]):
            blocked = len(getattr(sc, f"{kind}_unavailable", {}).get(who, []))
            avail = week - blocked
            if h > avail:
                blocking.append(f"{kind} {who} needs {h}h but only {avail}h available")
            elif h > 0.6 * avail:
                findings.append(f"{kind} {who} is tightly constrained: {h}h of {avail}h available")
        demand = sum(s.duration for s in self.ds.sessions)
        closed_week = [r for r, sl in sc.room_closed.items() if not sl]
        supply = (len(self.ds.rooms) - len(closed_week)) * week
        findings.append(f"Room-hours: demand {demand} vs supply {supply} ({demand / supply:.0%} utilisation floor)")
        cap = max(r.capacity for r in self.ds.rooms if r.name not in closed_week)
        for s in self.ds.sessions:
            if s.size > cap:
                findings.append(f"{s.label} ({s.size}) exceeds the largest room ({cap}); multi-room booking required")
        tightest = sorted(((h, k) for k, h in load.items()), reverse=True)[:5]
        out = {"findings": findings, "blocking": blocking,
               "tightest": [{"who": f"{k[0]}:{k[1]}", "hours": h} for h, k in tightest]}
        self.mem.log(st["wm"].run_id, "constraint_analysis", "analysis", out)
        return {"analysis": out}

    # ------------------------------------------------------------------ 7a
    def learning_recall(self, st):
        learned = self.mem.learned_weights()
        weights = {**DEFAULT_WEIGHTS, **learned, **(st["scenario"].weights or {})}
        self.mem.log(st["wm"].run_id, "learning", "weights_applied", {"learned": learned})
        return {"weights": weights}

    # ------------------------------------------------------------------ 3
    def scheduling(self, st):
        """Feasibility-first: hard constraints only, short time limit; result seeds the optimiser."""
        sc: Scenario = st["scenario"]
        feas = Scenario(**{**sc.to_dict(), "weights": {k: 0 for k in DEFAULT_WEIGHTS},
                           "time_limit_s": min(10.0, sc.time_limit_s)})
        r = solve(self.ds, feas, self.prefs)
        self.mem.log(st["wm"].run_id, "scheduling", "feasibility_solve",
                     {"status": r.status, "seconds": round(r.wall_time, 2), "message": r.message})
        return {"feasible": r}

    # ------------------------------------------------------------------ 4
    def optimization(self, st):
        sc: Scenario = st["scenario"]
        attempt = st.get("attempt", 0)
        run = Scenario(**{**sc.to_dict(), "weights": st["weights"],
                          "time_limit_s": sc.time_limit_s * (1 + attempt)})
        hint = st["feasible"].assignments if st.get("feasible") else None
        r = solve(self.ds, run, self.prefs, hint=hint)
        self.mem.log(st["wm"].run_id, "optimization", "weighted_solve",
                     {"attempt": attempt, "status": r.status, "objective": r.objective, "bound": r.bound,
                      "penalties": r.penalties, "seconds": round(r.wall_time, 2)})
        return {"result": r, "attempt": attempt + 1}

    # ------------------------------------------------------------------ 5
    def evaluation(self, st):
        r = st["result"]
        a = r.assignments
        v = verify(self.ds, a, st["scenario"]) if a else [{"code": "NO_SOLUTION", "message": r.message}]
        k = kpis(self.ds, a) if a else {}
        score = quality_score(k, v) if a else 0.0
        gap = None
        if r.objective is not None and r.bound is not None and r.objective > 0:
            gap = round((r.objective - r.bound) / r.objective, 3)
        self.mem.log(st["wm"].run_id, "evaluation", "verified",
                     {"violations": len(v), "score": score, "optimality_gap": gap})
        return {"violations": v, "kpis": k, "score": score, "optimality_gap": gap}

    # ------------------------------------------------------------------ 6b (Audit: decisions)
    def audit_decisions(self, st):
        r = st["result"]
        explanations = []
        for a in r.assignments:
            s = self.ds.session(a.session_id)
            cap = sum(self.ds.room(x).capacity for x in a.rooms)
            why = [f"{'+'.join(a.rooms)} seats {cap} for {s.size}"]
            if len(a.rooms) > 1:
                why.append("cohort exceeds every single room, so rooms are combined (relay/overflow)")
            explanations.append({"session_id": s.id, "placed": f"{DAYS[a.day]} {a.start:02d}:00-{a.end:02d}:00",
                                 "rationale": "; ".join(why)})
        self.mem.log(st["wm"].run_id, "audit", "decision_log", {"n": len(explanations)})
        return {"explanations": explanations}

    # ------------------------------------------------------------------ 7b
    def learning_record(self, st):
        r = st["result"]
        sc = st["scenario"]
        scd = sc.to_dict()
        if st.get("review") and scd.get("kind", "solve") == "solve":
            scd["kind"] = "draft"   # not live until a human approves it in human_review
        self.mem.save_run(st["wm"].run_id, scd, r.status, r.objective, st.get("score", 0.0),
                          st.get("kpis", {}), st.get("weights", {}),
                          r.to_dict()["assignments"], st.get("violations", []))
        return {}

    # ------------------------------------------------------------------ LLM reasoning
    def explain(self, st):
        """LLM writes an executive summary of the solved timetable: what is good, risks, recommended actions."""
        if not self.llm_call or not st.get("result") or not st["result"].assignments:
            return {}
        k, an = st.get("kpis", {}), st.get("analysis", {})
        prompt = ("You are the timetabling lead at a university school. Write a short executive summary (max 150 "
                  "words, plain English, 3-5 bullet points) of this automatically generated weekly timetable for "
                  "the Timetabling Office: overall quality, the main remaining compromises, any risk, and one "
                  "recommended action. Use only these facts.\n\n"
                  f"Scenario: {st['scenario'].name}\nSolver status: {st['result'].status}; quality score "
                  f"{st.get('score')}/100; hard-constraint violations: {len(st.get('violations', []))}\n"
                  f"KPIs: {k}\nRemaining soft-constraint hits: {st['result'].penalties}\n"
                  f"Data-quality findings: {[i['message'] for i in st.get('data_issues', []) if i['severity'] != 'info']}\n"
                  f"Constraint analysis: {an.get('findings', [])[:6]}")
        try:
            text = self.llm_call(prompt, "solver_explain")
        except Exception as e:  # the timetable must not depend on the LLM being available
            text = f"(LLM summary unavailable: {e})"
        self.mem.log(st["wm"].run_id, "explain", "llm_summary", {"text": text})
        return {"explanation": text}

    # ------------------------------------------------------------------ Human-in-the-Loop
    def human_review(self, st):
        if not st.get("review") or not st.get("result") or not st["result"].assignments:
            return {}
        rid = st["wm"].run_id
        decision = interrupt({"type": "publish_timetable", "run_id": rid, "score": st.get("score"),
                              "violations": len(st.get("violations", [])), "kpis": st.get("kpis", {}),
                              "explanation": st.get("explanation", "")})
        ok = isinstance(decision, dict) and decision.get("approved")
        self.mem.set_kind(rid, "solve" if ok else "rejected")
        self.mem.log(rid, "human", "published" if ok else "rejected", decision)
        return {"published": bool(ok)}

    def report(self, st):
        r = st.get("result")
        return {"summary": {
            "run_id": st["wm"].run_id,
            "scenario": st["scenario"].name,
            "status": r.status if r else "BLOCKED",
            "score": st.get("score", 0.0),
            "violations": len(st.get("violations", [])),
            "objective": r.objective if r else None,
            "optimality_gap": st.get("optimality_gap"),
            "blocking": st.get("analysis", {}).get("blocking", []),
            "explanation": st.get("explanation"),
            "published": st.get("published", not st.get("review")),
        }}

    # ------------------------------------------------------------------ learning from feedback
    def learn_from_feedback(self) -> list[dict]:
        """Raise the weight of soft constraints users repeatedly complain about (bounded, auditable)."""
        changes = []
        fb = self.mem.feedback()
        counts = defaultdict(int)
        for f in fb:
            if f["rating"] <= 3:
                for t in f["tags"]:
                    counts[t] += 1
        current = {**DEFAULT_WEIGHTS, **self.mem.learned_weights()}
        for tag, n in counts.items():
            key = FEEDBACK_TAG_TO_WEIGHT.get(tag)
            if not key:
                continue
            new = min(DEFAULT_WEIGHTS[key] * 4, DEFAULT_WEIGHTS[key] * (1 + 0.25 * n))
            if abs(new - current[key]) > 1e-9:
                self.mem.set_weight(key, new, f"{n} low-rated feedback item(s) tagged '{tag}'")
                changes.append({"weight": key, "from": current[key], "to": new, "evidence": n})
        return changes


class PipelineState(TypedDict, total=False):
    scenario: Any
    wm: Any
    review: bool
    attempt: int
    data_issues: list
    analysis: dict
    weights: dict
    feasible: Any
    result: Any
    violations: list
    kpis: dict
    score: float
    optimality_gap: Any
    explanations: list
    explanation: str
    published: bool
    summary: dict


NODES = ("coordinator", "audit_data", "constraint_analysis", "learning_recall", "scheduling", "optimization",
         "evaluation", "audit_decisions", "learning_record", "explain", "human_review", "report")
ALLOWED_TYPES = [("timetabler.model", "Scenario"), ("timetabler.model", "Assignment"),
                 ("timetabler.solver", "SolveResult"), ("timetabler.memory", "WorkingMemory")]


def build_graph(agents: Agents) -> StateGraph:
    g = StateGraph(PipelineState)
    for name in NODES:
        g.add_node(name, getattr(agents, name))
    g.set_entry_point("coordinator")
    g.add_edge("coordinator", "audit_data")
    g.add_edge("audit_data", "constraint_analysis")
    g.add_conditional_edges("constraint_analysis",
                            lambda s: "report" if s["analysis"]["blocking"] else "learning_recall",
                            ["report", "learning_recall"])
    g.add_edge("learning_recall", "scheduling")
    g.add_conditional_edges("scheduling",
                            lambda s: "optimization" if s["feasible"].assignments else "report",
                            ["optimization", "report"])
    g.add_edge("optimization", "evaluation")

    def after_eval(s):
        retry = (s["violations"] or not s["result"].assignments) and s["attempt"] < 2
        return "optimization" if retry else "audit_decisions"
    g.add_conditional_edges("evaluation", after_eval, ["optimization", "audit_decisions"])
    g.add_edge("audit_decisions", "learning_record")
    g.add_edge("learning_record", "explain")
    g.add_edge("explain", "human_review")
    g.add_edge("human_review", "report")
    g.add_edge("report", END)
    return g


def pipeline_checkpointer(path: str):
    """Checkpointer for review mode (the graph must persist while it waits for a human)."""
    import sqlite3
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite import SqliteSaver
    cp = SqliteSaver(sqlite3.connect(path, check_same_thread=False),
                     serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_TYPES))
    cp.setup()
    return cp


def _drive(graph, inp, cfg, on_step):
    trace, state = [], {}
    t0 = time.time()
    for chunk in graph.stream(inp, cfg, stream_mode="updates"):
        for node, upd in chunk.items():
            if node == "__interrupt__":
                state["__interrupt__"] = upd
                continue
            trace.append({"node": node, "seconds": round(time.time() - t0, 3)})
            t0 = time.time()
            if on_step:
                on_step(node, upd or {})
    final = graph.get_state(cfg).values if cfg.get("configurable") else None
    return trace, final, state


def run_pipeline(ds: Dataset, mem: LongTermMemory, scenario: Scenario | None = None,
                 preferences: dict | None = None, on_step=None, llm_call=None, review: bool = False,
                 checkpointer=None, thread_id: str | None = None) -> dict:
    """Run the agent graph. With review=True the graph pauses at human_review (needs a checkpointer);
    the returned state then contains '__interrupt__' and the run is a draft until resume_pipeline()."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    agents = Agents(ds, mem, preferences, llm_call)
    cp = checkpointer or InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_TYPES))
    graph = build_graph(agents).compile(checkpointer=cp)
    wm = WorkingMemory()
    cfg = {"configurable": {"thread_id": thread_id or f"solve-{wm.run_id}"}}
    trace, final, extra = _drive(graph, {"scenario": scenario or Scenario(), "wm": wm, "review": review},
                                 cfg, on_step)
    out = dict(final or {})
    out["trace"] = trace
    out["thread_id"] = cfg["configurable"]["thread_id"]
    if "__interrupt__" in extra:
        out["__interrupt__"] = [i.value for i in extra["__interrupt__"]]
        out.setdefault("summary", {"run_id": wm.run_id, "status": "AWAITING_REVIEW"})
    return out


def resume_pipeline(ds: Dataset, mem: LongTermMemory, thread_id: str, approved: bool, note: str = "",
                    by: str = "human", preferences: dict | None = None, checkpointer=None, llm_call=None) -> dict:
    from langgraph.types import Command
    agents = Agents(ds, mem, preferences, llm_call)
    graph = build_graph(agents).compile(checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": thread_id}}
    trace, final, _ = _drive(graph, Command(resume={"approved": approved, "note": note, "by": by}), cfg, None)
    return {**(final or {}), "trace": trace}
