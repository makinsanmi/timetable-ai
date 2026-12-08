"""Core domain model for the university timetabling problem."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
DAY_START = 9          # first teaching hour (09:00)
DAY_END = 17           # last teaching hour ends at 17:00
HOURS = list(range(DAY_START, DAY_END))   # hourly slot starts: 9..16
N_HOURS = len(HOURS)


@dataclass
class Session:
    """One weekly teaching event (a row in the dataset)."""
    id: str
    module: str
    kind: str                 # Lecture | Lab | Tutorial
    groups: list[str]
    size: int
    staff: list[str]
    duration: int             # hours
    source_row: int = 0

    @property
    def label(self) -> str:
        return f"{self.module} {self.kind}"


@dataclass
class Room:
    name: str
    capacity: int
    kinds: list[str] = field(default_factory=lambda: ["Lecture", "Lab", "Tutorial"])


@dataclass
class Assignment:
    session_id: str
    day: int                  # 0..4
    start: int                # clock hour, e.g. 9
    rooms: list[str]
    duration: int = 1

    @property
    def end(self) -> int:
        return self.start + self.duration

    def hours(self) -> range:
        return range(self.start, self.end)


@dataclass
class Issue:
    severity: str             # error | warning | info
    code: str
    message: str
    ref: Optional[str] = None

    def to_dict(self):
        return asdict(self)


@dataclass
class Dataset:
    sessions: list[Session]
    rooms: list[Room]
    slot_table: dict[int, list[str]]      # duration -> allowed start labels (as published)
    issues: list[Issue] = field(default_factory=list)

    @property
    def groups(self) -> list[str]:
        return sorted({g for s in self.sessions for g in s.groups})

    @property
    def staff(self) -> list[str]:
        return sorted({p for s in self.sessions for p in s.staff})

    @property
    def modules(self) -> list[str]:
        return sorted({s.module for s in self.sessions})

    def session(self, sid: str) -> Session:
        return self._index()[sid]

    def _index(self):
        if not hasattr(self, "_idx"):
            self._idx = {s.id: s for s in self.sessions}
        return self._idx

    def room(self, name: str) -> Room:
        return next(r for r in self.rooms if r.name == name)

    def to_dict(self):
        return {
            "sessions": [asdict(s) for s in self.sessions],
            "rooms": [asdict(r) for r in self.rooms],
            "slot_table": self.slot_table,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class Scenario:
    """What-if / operational overrides applied on top of the base dataset."""
    name: str = "baseline"
    kind: str = "solve"          # "solve" runs can become the live timetable; "what_if" runs never do
    staff_unavailable: dict[str, list[list[int]]] = field(default_factory=dict)  # staff -> [[day, hour], ...]
    room_closed: dict[str, list[list[int]]] = field(default_factory=dict)        # room -> [[day, hour], ...] ; [] = whole week
    group_unavailable: dict[str, list[list[int]]] = field(default_factory=dict)
    pinned: dict[str, dict] = field(default_factory=dict)                        # session_id -> {day,start,rooms?}
    extra_rooms: list[dict] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    time_limit_s: float = 30.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "Scenario":
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self):
        return asdict(self)
