"""Independent verification + KPIs. Deliberately does NOT reuse solver code, so it can catch solver bugs."""
from __future__ import annotations

from collections import defaultdict
from statistics import pstdev

from .model import DAYS, DAY_END, DAY_START, HOURS, Assignment, Dataset, Scenario


def verify(ds: Dataset, assignments: list[Assignment], scenario: Scenario | None = None) -> list[dict]:
    """Return a list of hard-constraint violations (empty == valid timetable)."""
    scenario = scenario or Scenario()
    v: list[dict] = []
    by_id = {a.session_id: a for a in assignments}
    for s in ds.sessions:
        if s.id not in by_id:
            v.append({"code": "UNSCHEDULED", "ref": s.id, "message": f"{s.label} is not scheduled"})
    room_cap = {r.name: r.capacity for r in ds.rooms}
    occ = defaultdict(list)
    closed = {(r, d, h) for r, sl in scenario.room_closed.items() for d, h in sl}
    closed_week = {r for r, sl in scenario.room_closed.items() if not sl}
    staff_block = {(p, d, h) for p, sl in scenario.staff_unavailable.items() for d, h in sl}
    for a in assignments:
        s = ds.session(a.session_id)
        if a.start < DAY_START or a.start + s.duration > DAY_END:
            v.append({"code": "OUTSIDE_HOURS", "ref": s.id, "message": f"{s.label} outside teaching hours"})
        cap = sum(room_cap.get(r, 0) for r in a.rooms)
        if cap < s.size:
            v.append({"code": "CAPACITY", "ref": s.id,
                      "message": f"{s.label}: {s.size} students in {'+'.join(a.rooms)} (cap {cap})"})
        for h in range(a.start, a.start + s.duration):
            for r in a.rooms:
                occ[("room", r, a.day, h)].append(s.id)
                if (r, a.day, h) in closed or r in closed_week:
                    v.append({"code": "ROOM_CLOSED", "ref": s.id, "message": f"{r} closed {DAYS[a.day]} {h}:00"})
            for p in s.staff:
                occ[("staff", p, a.day, h)].append(s.id)
                if (p, a.day, h) in staff_block:
                    v.append({"code": "STAFF_UNAVAILABLE", "ref": s.id,
                              "message": f"{p} unavailable {DAYS[a.day]} {h}:00"})
            for g in s.groups:
                occ[("group", g, a.day, h)].append(s.id)
    for (kind, who, d, h), ids in occ.items():
        if len(ids) > 1:
            v.append({"code": f"{kind.upper()}_CLASH", "ref": who,
                      "message": f"{who} double-booked {DAYS[d]} {h}:00 ({', '.join(ids)})"})
    return v


def kpis(ds: Dataset, assignments: list[Assignment]) -> dict:
    room_cap = {r.name: r.capacity for r in ds.rooms}
    total_room_hours = len(ds.rooms) * len(DAYS) * len(HOURS)
    used_room_hours = 0
    seat_util = []
    group_day = defaultdict(set)
    staff_day = defaultdict(lambda: defaultdict(int))
    group_hours = defaultdict(lambda: defaultdict(list))
    lunch = wed_pm = 0
    day_load = [0] * len(DAYS)
    for a in assignments:
        s = ds.session(a.session_id)
        used_room_hours += s.duration * len(a.rooms)
        seat_util.append(s.size / sum(room_cap[r] for r in a.rooms))
        day_load[a.day] += s.duration
        if a.start <= 12 < a.start + s.duration:
            lunch += 1
        if a.day == 2 and a.start + s.duration > 13:
            wed_pm += 1
        for g in s.groups:
            group_day[g].add(a.day)
            group_hours[g][a.day].extend(range(a.start, a.start + s.duration))
        for p in s.staff:
            staff_day[p][a.day] += s.duration
    gaps = 0
    for g, days in group_hours.items():
        for d, hrs in days.items():
            hs = sorted(set(hrs))
            gaps += (hs[-1] - hs[0] + 1) - len(hs)
    staff_max = {p: max(dd.values()) for p, dd in staff_day.items()}
    staff_week = {p: sum(dd.values()) for p, dd in staff_day.items()}
    return {
        "sessions_scheduled": len(assignments),
        "sessions_total": len(ds.sessions),
        "room_hour_utilisation": round(used_room_hours / total_room_hours, 3),
        "mean_seat_utilisation": round(sum(seat_util) / max(1, len(seat_util)), 3),
        "student_idle_hours": gaps,
        "lunch_hour_sessions": lunch,
        "wednesday_pm_sessions": wed_pm,
        "staff_days_over_4h": sum(1 for dd in staff_day.values() for h in dd.values() if h > 4),
        "max_staff_daily_hours": max(staff_max.values()) if staff_max else 0,
        "staff_load_stdev": round(pstdev(staff_week.values()), 2) if staff_week else 0,
        "mean_group_campus_days": round(sum(len(v) for v in group_day.values()) / max(1, len(group_day)), 2),
        "daily_teaching_hours": dict(zip(DAYS, day_load)),
    }


def quality_score(k: dict, violations: list) -> float:
    """0-100 headline score. Hard violations zero the score."""
    if violations or k["sessions_scheduled"] < k["sessions_total"]:
        return 0.0
    score = 100.0
    score -= 2.0 * k["student_idle_hours"]
    score -= 1.0 * k["lunch_hour_sessions"]
    score -= 1.5 * k["wednesday_pm_sessions"]
    score -= 2.0 * k["staff_days_over_4h"]
    score -= 20 * max(0, 0.6 - k["mean_seat_utilisation"])
    return round(max(0.0, score), 1)
