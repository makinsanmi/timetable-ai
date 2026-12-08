"""Built-in plugin: read the current timetable (schedule, free slots, quality metrics)."""
from __future__ import annotations

import json
import re

from langchain_core.tools import tool

from ..evaluation import kpis
from ..model import DAYS, HOURS

PLUGIN = {"name": "timetable", "label": "Timetable lookup",
          "description": "Look up sessions, free slots and quality metrics in the live timetable.",
          "roles": None, "external": False, "hitl": False,
          "tools": ["get_schedule", "find_free_slots", "get_kpis"]}


def _day(d: str | None) -> int | None:
    if not d:
        return None
    for i, n in enumerate(DAYS):
        if d.strip().lower().startswith(n.lower()):
            return i
    raise ValueError(f"Unknown day {d!r}; use Mon..Fri")


def _many(v: str) -> list[str]:
    """'CS2, BIT2 / CGA2' -> ['CS2', 'BIT2', 'CGA2'] (models often pass several values in one field)."""
    return [x.upper() for x in re.split(r"[,;/&]+|\s+and\s+|\s+", v or "") if x.strip()]


def _check(ds, groups, staff, rooms, modules=()):
    """Unknown names must fail loudly; a silent 'no match' made a busy person look free."""
    known = {"group": set(ds.groups), "staff": set(ds.staff), "room": {r.name for r in ds.rooms},
             "module": set(ds.modules)}
    bad = [f"{k} {v!r}" for k, vals in (("group", groups), ("staff", staff), ("room", rooms), ("module", modules))
           for v in vals if v not in known[k]]
    if bad:
        raise ValueError("Unknown " + ", ".join(bad) + ". Check the spelling; groups look like CS4, staff like MZ, "
                         "rooms like N533, modules like CM2003.")


def make_tools(env):
    ctx = env.ctx

    @tool
    def get_schedule(group: str = "", staff: str = "", room: str = "", module: str = "", day: str = "") -> str:
        """List sessions in the live timetable. Filter by any of: student group (e.g. CS4), staff initials
        (e.g. MZ), room (e.g. N533), module code (e.g. CM2003) or day (Mon..Fri). Leave a filter empty to skip it.
        Each filter may list several values separated by commas (e.g. group="CS2, BIT2"): a session matches if it
        involves ANY of them. Different filters are combined with AND."""
        ds, di = ctx.ds, _day(day)
        G, S, R, M = _many(group), _many(staff), _many(room), _many(module)
        _check(ds, G, S, R, M)
        rows = []
        for a in ctx.assignments():
            s = ds.session(a.session_id)
            if G and not set(G) & set(s.groups):
                continue
            if S and not set(S) & set(s.staff):
                continue
            if R and not set(R) & set(a.rooms):
                continue
            if M and s.module not in M:
                continue
            if di is not None and a.day != di:
                continue
            rows.append({"session": s.id, "module": s.module, "type": s.kind, "day": DAYS[a.day],
                         "time": f"{a.start:02d}:00-{a.end:02d}:00", "rooms": a.rooms, "staff": s.staff,
                         "groups": s.groups, "students": s.size})
        rows.sort(key=lambda r: (DAYS.index(r["day"]), r["time"]))
        return json.dumps(rows[:60]) if rows else "No sessions match those filters."

    @tool
    def find_free_slots(group: str = "", staff: str = "", room: str = "", day: str = "", hours: int = 1) -> str:
        """Find times (Mon-Fri, 09:00-17:00) when ALL the named group, staff member and/or room are free for
        `hours` consecutive hours. Give at least one of group, staff, room; each may list several values separated
        by commas (e.g. group="BIT2, CS2", staff="DL, KH") and then ALL of them must be free. Optionally one day."""
        if not (group or staff or room):
            return "Give at least one of group, staff or room."
        ds, di = ctx.ds, _day(day)
        G, S, R = set(_many(group)), set(_many(staff)), set(_many(room))
        _check(ds, G, S, R)
        busy = set()
        for a in ctx.assignments():
            s = ds.session(a.session_id)
            if G & set(s.groups) or S & set(s.staff) or R & set(a.rooms):
                busy.update((a.day, h) for h in range(a.start, a.end))
        out = []
        for d in ([di] if di is not None else range(5)):
            for h in HOURS:
                if h + hours <= 17 and all((d, x) not in busy for x in range(h, h + hours)):
                    out.append(f"{DAYS[d]} {h:02d}:00-{h + hours:02d}:00")
        return json.dumps(out) if out else "No common free slot."

    @tool
    def get_kpis() -> str:
        """Quality metrics of the live timetable: sessions placed, idle hours, lunch-hour and Wednesday-afternoon
        sessions, staff overload, room and seat utilisation, daily teaching hours, and the 0-100 quality score."""
        run = ctx.current_run()
        return json.dumps({**kpis(ctx.ds, ctx.assignments()), "quality_score": run["score"], "version": run["id"]})

    return [get_schedule, find_free_slots, get_kpis]
