"""Built-in plugin: propose a timetable change. Human-in-the-loop: the graph pauses for approval before committing."""
from __future__ import annotations

import json

from langchain_core.tools import tool
from langgraph.types import interrupt

from ..evaluation import kpis, quality_score, verify
from ..model import DAYS, Assignment, Scenario

PLUGIN = {"name": "changes", "label": "Propose timetable changes (needs approval)",
          "description": "Validates a proposed move against every hard constraint, then pauses for a human to "
                         "approve or reject it. Only approved moves are saved as a new timetable version.",
          "roles": ["office", "admin"], "external": False, "hitl": True, "tools": ["propose_session_move"]}


def make_tools(env):
    ctx = env.ctx

    @tool
    def propose_session_move(session_id: str, day: str, start_hour: int, room: str, reason: str) -> str:
        """Propose moving one session (id like CM3068-LEC1) to a new day (Mon..Fri), start hour (9-16) and room
        (use 'N533+N528' for combined rooms). The change is checked against all hard constraints and then shown
        to a human for approval; it is only saved if they approve."""
        ds = ctx.ds
        sid = session_id.strip().upper()
        try:
            s = ds.session(sid)
        except KeyError:
            return f"Unknown session id {session_id!r}."
        d = [n.lower() for n in DAYS].index(day[:3].lower()) if day[:3].lower() in [n.lower() for n in DAYS] else None
        if d is None:
            return "day must be Mon..Fri"
        trial = [Assignment(a.session_id, a.day, a.start, list(a.rooms), a.duration) for a in ctx.assignments()]
        old = next(a for a in trial if a.session_id == sid)
        before = f"{DAYS[old.day]} {old.start:02d}:00 in {'+'.join(old.rooms)}"
        old.day, old.start, old.rooms = d, int(start_hour), [r.strip().upper() for r in room.split("+")]
        v = verify(ds, trial, Scenario.from_dict(ctx.current_run()["scenario"]))
        if v:
            return "Rejected by hard constraints, not sent for approval: " + "; ".join(x["message"] for x in v[:6])
        run = ctx.current_run()
        k_old, k_new = run["kpis"], kpis(ds, trial)
        delta = {k: [k_old.get(k), v] for k, v in k_new.items() if isinstance(v, (int, float))
                 and isinstance(k_old.get(k), (int, float)) and round(v - k_old[k], 3) != 0}
        proposal = {"session": sid, "label": s.label, "from": before,
                    "to": f"{DAYS[d]} {int(start_hour):02d}:00 in {room.upper()}", "reason": reason,
                    "groups": s.groups, "staff": s.staff, "students": s.size, "kpi_changes": delta,
                    "base_version": run["id"], "score_before": run["score"],
                    "score_after": quality_score(k_new, [])}
        # The graph pauses here (HITL). On resume this tool runs again from the top against the CURRENT
        # timetable, so the checks above are repeated at approval time.
        decision = interrupt({"type": "approve_change", "proposal": proposal})
        if not (isinstance(decision, dict) and decision.get("approved")):
            note = decision.get("note", "") if isinstance(decision, dict) else ""
            return f"The reviewer rejected the change. {note}".strip()
        seen = decision.get("proposal") or {}
        if seen and (seen.get("base_version"), seen.get("to"), seen.get("score_after")) != (
                proposal["base_version"], proposal["to"], proposal["score_after"]):
            return ("Not applied: the timetable changed after the reviewer saw this proposal, so the approved "
                    "numbers are out of date. Propose the move again.")
        rid = ctx.commit_assignments(trial, f"{sid} moved: {reason}"[:80], decision.get("by", env.user["username"]),
                                     approval=decision)
        return json.dumps({"approved": True, "new_version": rid, **proposal})

    return [propose_session_move]
