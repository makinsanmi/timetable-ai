"""CP-SAT timetabling model: hard constraints are enforced, soft constraints are weighted penalties.

Decision variable x[s, o, d, t] = 1 if session s uses room-option o on day d starting at hour t.
A room-option is a single room, or (only when no single room is large enough) a combination of rooms
whose total capacity covers the cohort.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from .model import DAYS, DAY_END, DAY_START, HOURS, Assignment, Dataset, Scenario

DEFAULT_WEIGHTS: dict[str, float] = {
    "student_gap": 6,          # idle hour between two classes for a student group
    "lunch_clash": 4,          # group taught across 12:00-13:00
    "wed_afternoon": 5,        # teaching on Wednesday after 13:00 (sports/enrichment afternoon)
    "late_finish": 2,          # per session ending at 17:00
    "early_start": 1,          # per session starting at 09:00
    "staff_overload": 8,       # per staff hour above the daily comfort limit
    "group_overload": 6,       # per group hour above the daily comfort limit
    "practical_before_lecture": 5,  # lab/tutorial scheduled on an earlier day than the module's lecture
    "same_module_same_day": 2,  # two sessions of the same module on the same day
    "room_waste": 1,           # per 10 empty seats
    "multi_room": 20,          # combined-room booking (oversize cohort)
    "staff_preference": 10,    # session placed in a staff member's 'avoid' slot
}
STAFF_DAILY_LIMIT = 4
GROUP_DAILY_LIMIT = 6


@dataclass
class SolveResult:
    status: str
    assignments: list[Assignment] = field(default_factory=list)
    objective: float | None = None
    bound: float | None = None
    penalties: dict[str, float] = field(default_factory=dict)
    wall_time: float = 0.0
    message: str = ""

    def to_dict(self):
        return {
            "status": self.status,
            "objective": self.objective,
            "bound": self.bound,
            "penalties": self.penalties,
            "wall_time": round(self.wall_time, 2),
            "message": self.message,
            "assignments": [
                {"session_id": a.session_id, "day": a.day, "start": a.start,
                 "duration": a.duration, "rooms": a.rooms}
                for a in self.assignments
            ],
        }


def room_options(ds: Dataset, size: int, kind: str, closed_week: set[str]) -> list[tuple[str, ...]]:
    rooms = [r for r in ds.rooms if kind in r.kinds and r.name not in closed_week]
    singles = [(r.name,) for r in rooms if r.capacity >= size]
    if singles:
        return singles
    for k in (2, 3):
        combos = [tuple(r.name for r in c) for c in itertools.combinations(rooms, k)
                  if sum(r.capacity for r in c) >= size]
        if combos:
            cap = {r.name: r.capacity for r in rooms}
            combos.sort(key=lambda c: sum(cap[n] for n in c))
            return combos[:4]
    return []


def allowed_starts(ds: Dataset, duration: int) -> list[int]:
    if duration in ds.slot_table and ds.slot_table[duration]:
        starts = sorted({int(lbl[:2]) for lbl in ds.slot_table[duration]})
        return [t for t in starts if t + duration <= DAY_END]
    return [t for t in HOURS if t + duration <= DAY_END]


def solve(ds: Dataset, scenario: Scenario | None = None, preferences: dict | None = None,
          workers: int = 8, hint: list[Assignment] | None = None) -> SolveResult:
    scenario = scenario or Scenario()
    preferences = preferences or {}
    W = {**DEFAULT_WEIGHTS, **(scenario.weights or {})}
    t0 = time.time()
    m = cp_model.CpModel()

    if scenario.extra_rooms:  # work on a shallow copy so the shared dataset is never mutated
        import copy
        from .model import Room
        ds = copy.copy(ds)
        ds.rooms = ds.rooms + [Room(**r) for r in scenario.extra_rooms if r["name"] not in {x.name for x in ds.rooms}]

    closed_week = {r for r, slots in scenario.room_closed.items() if not slots}
    closed_slots = {(r, d, h) for r, slots in scenario.room_closed.items() for d, h in slots}
    staff_block = {(p, d, h) for p, slots in scenario.staff_unavailable.items() for d, h in slots}
    group_block = {(g, d, h) for g, slots in scenario.group_unavailable.items() for d, h in slots}
    avoid = {(p, d, h) for p, pref in preferences.items() for d, h in pref.get("avoid", [])}

    x: dict[tuple, cp_model.IntVar] = {}
    opts: dict[str, list[tuple[str, ...]]] = {}
    room_use: dict[tuple, list] = {}
    staff_use: dict[tuple, list] = {}
    group_use: dict[tuple, list] = {}
    penalties: dict[str, list] = {k: [] for k in W}
    day_of: dict[str, list] = {}

    for s in ds.sessions:
        o_list = room_options(ds, s.size, s.kind, closed_week)
        if not o_list:
            return SolveResult("INFEASIBLE", message=f"No room (or room combination) can host {s.label} ({s.size}).",
                               wall_time=time.time() - t0)
        opts[s.id] = o_list
        pin = scenario.pinned.get(s.id)
        vars_s = []
        for oi, o in enumerate(o_list):
            if pin and pin.get("rooms") and list(o) != list(pin["rooms"]):
                continue
            cap = sum(ds.room(n).capacity for n in o)
            for d in range(len(DAYS)):
                if pin and pin.get("day") is not None and pin["day"] != d:
                    continue
                for t in allowed_starts(ds, s.duration):
                    if pin and pin.get("start") is not None and pin["start"] != t:
                        continue
                    hrs = range(t, t + s.duration)
                    if any((r, d, h) in closed_slots for r in o for h in hrs):
                        continue
                    if any((p, d, h) in staff_block for p in s.staff for h in hrs):
                        continue
                    if any((g, d, h) in group_block for g in s.groups for h in hrs):
                        continue
                    v = m.NewBoolVar(f"x_{s.id}_{oi}_{d}_{t}")
                    x[(s.id, oi, d, t)] = v
                    vars_s.append((v, d, t))
                    for h in hrs:
                        for r in o:
                            room_use.setdefault((r, d, h), []).append(v)
                        for p in s.staff:
                            staff_use.setdefault((p, d, h), []).append(v)
                        for g in s.groups:
                            group_use.setdefault((g, d, h), []).append(v)
                    # per-placement soft costs
                    if t <= 12 < t + s.duration:
                        penalties["lunch_clash"].append(v)
                    if d == 2 and t + s.duration > 13:
                        penalties["wed_afternoon"].append(v)
                    if t + s.duration == DAY_END:
                        penalties["late_finish"].append(v)
                    if t == DAY_START:
                        penalties["early_start"].append(v)
                    waste = (cap - s.size) // 10
                    for _ in range(int(waste)):
                        penalties["room_waste"].append(v)
                    if len(o) > 1:
                        penalties["multi_room"].append(v)
                    n_avoid = sum((p, d, h) in avoid for p in s.staff for h in hrs)
                    for _ in range(n_avoid):
                        penalties["staff_preference"].append(v)
        if not vars_s:
            return SolveResult("INFEASIBLE", message=f"{s.label} has no admissible slot under this scenario.",
                               wall_time=time.time() - t0)
        # HARD: every session scheduled exactly once
        m.AddExactlyOne(v for v, _, _ in vars_s)
        for d in range(len(DAYS)):
            dv = m.NewBoolVar(f"day_{s.id}_{d}")
            m.Add(dv == sum(v for v, dd, _ in vars_s if dd == d))
            day_of.setdefault(s.id, []).append(dv)

    # HARD: no double booking of rooms, staff, student groups
    for vs in itertools.chain(room_use.values(), staff_use.values(), group_use.values()):
        if len(vs) > 1:
            m.AddAtMostOne(vs)

    # SOFT: daily load limits
    def overload(use, key_list, limit, name, pen):
        for who in key_list:
            for d in range(len(DAYS)):
                load = sum(sum(use.get((who, d, h), [])) for h in HOURS)
                ex = m.NewIntVar(0, len(HOURS), f"ov_{name}_{who}_{d}")
                m.Add(ex >= load - limit)
                pen.append(ex)

    overload(staff_use, ds.staff, STAFF_DAILY_LIMIT, "staff", penalties["staff_overload"])
    overload(group_use, ds.groups, GROUP_DAILY_LIMIT, "group", penalties["group_overload"])

    # SOFT: student idle gaps (compactness)
    for g in ds.groups:
        for d in range(len(DAYS)):
            occ = [sum(group_use.get((g, d, h), [])) for h in HOURS]
            for i in range(1, len(HOURS) - 1):
                before = m.NewBoolVar("")
                after = m.NewBoolVar("")
                for j in range(i):
                    m.Add(before >= occ[j])
                for j in range(i + 1, len(HOURS)):
                    m.Add(after >= occ[j])
                gap = m.NewBoolVar(f"gap_{g}_{d}_{i}")
                m.Add(gap >= before + after - occ[i] - 1)
                penalties["student_gap"].append(gap)

    # SOFT: teaching continuity (lecture should precede practicals in the week) and spread
    by_module: dict[str, list] = {}
    for s in ds.sessions:
        by_module.setdefault(s.module, []).append(s)
    for mod, ss in by_module.items():
        lects = [s for s in ss if s.kind == "Lecture"]
        pracs = [s for s in ss if s.kind != "Lecture"]
        dayidx = {s.id: sum(d * dv for d, dv in enumerate(day_of[s.id])) for s in ss}
        for L in lects:
            for P in pracs:
                early = m.NewBoolVar(f"pbl_{P.id}_{L.id}")
                m.Add(dayidx[P.id] >= dayidx[L.id]).OnlyEnforceIf(early.Not())
                penalties["practical_before_lecture"].append(early)
        for a, b in itertools.combinations(ss, 2):
            for d in range(len(DAYS)):
                both = m.NewBoolVar("")
                m.Add(both >= day_of[a.id][d] + day_of[b.id][d] - 1)
                penalties["same_module_same_day"].append(both)

    m.Minimize(sum(int(W[k] * 10) * sum(v) for k, v in penalties.items() if v))

    if hint:
        for a in hint:
            for (sid, oi, d, t), v in x.items():
                if sid == a.session_id:
                    m.AddHint(v, int(d == a.day and t == a.start and list(opts[sid][oi]) == list(a.rooms)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(scenario.time_limit_s)
    solver.parameters.num_workers = workers
    st = solver.Solve(m)
    status = solver.StatusName(st)
    res = SolveResult(status=status, wall_time=time.time() - t0)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        res.message = "No timetable satisfies all hard constraints under this scenario."
        return res
    for (sid, oi, d, t), v in x.items():
        if solver.Value(v):
            res.assignments.append(Assignment(sid, d, t, list(opts[sid][oi]), ds.session(sid).duration))
    res.objective = solver.ObjectiveValue() / 10
    res.bound = solver.BestObjectiveBound() / 10
    res.penalties = {k: float(sum(solver.Value(i) for i in v)) for k, v in penalties.items()}
    return res
