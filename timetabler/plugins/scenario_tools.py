"""Built-in plugin: what-if analysis with the optimisation agents (does not change the live timetable)."""
from __future__ import annotations

import json

from langchain_core.tools import tool

from ..model import DAYS, Scenario

PLUGIN = {"name": "scenario", "label": "What-if analysis",
          "description": "Re-solves the week with the optimisation agents under a hypothetical change and reports "
                         "the impact. Takes about 20 seconds; never changes the live timetable.",
          "roles": ["staff", "office", "admin"], "external": False, "hitl": False, "tools": ["run_what_if"]}


def make_tools(env):
    ctx = env.ctx

    @tool
    def run_what_if(staff_away: str = "", day: str = "", from_hour: int = 9, to_hour: int = 17,
                    close_room: str = "") -> str:
        """Test a hypothetical change: a staff member (initials) away on a day (Mon..Fri) between from_hour and
        to_hour (clock hours 9-17), and/or a room closed all week. Returns feasibility, score and KPI changes."""
        sc = Scenario(name="assistant what-if", time_limit_s=15)
        if staff_away:
            d = [n.lower() for n in DAYS].index(day[:3].lower()) if day else None
            days = [d] if d is not None else range(5)
            sc.staff_unavailable = {staff_away.upper(): [[x, h] for x in days for h in range(from_hour, to_hour)]}
        if close_room:
            sc.room_closed = {close_room.upper(): []}
        if not (staff_away or close_room):
            return "Describe a change: staff_away (with day/hours) and/or close_room."
        out = ctx.what_if(sc)
        s = out["summary"]
        return json.dumps({"status": s["status"], "score": s["score"], "baseline_score": out.get("baseline_score"),
                           "hard_violations": s["violations"], "blocking": s.get("blocking"),
                           "kpi_changes": {k: v for k, v in (out.get("kpi_delta") or {}).items() if v}})

    return [run_what_if]
