"""Ingest the RGU CSDM timetabling dataset (.docx) into the domain model.

The document holds three tables:
  T0  Modules | Groups | Total of Students | Staff | Duration (hours) | Type
  T1  Rooms / Seating Capacity (transposed)
  T2  Available timeslots per duration
Data-quality findings are attached to Dataset.issues (consumed by the Audit agent).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .model import Dataset, Issue, Room, Session, DAY_START, DAY_END

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "rgu_dataset.docx"

_TIME = re.compile(r"(\d{1,2}):(\d{2})\s*[–\-]\s*(\d{1,2}):(\d{2})")


def _split(cell: str) -> list[str]:
    return [p.strip() for p in cell.split(",") if p.strip()]


def load_docx(path: str | Path = DEFAULT_PATH) -> Dataset:
    import docx  # python-docx

    doc = docx.Document(str(path))
    if len(doc.tables) < 3:
        raise ValueError(f"Expected 3 tables in {path}, found {len(doc.tables)}")
    t_sessions, t_rooms, t_slots = doc.tables[:3]
    issues: list[Issue] = []

    # ---- sessions ------------------------------------------------------
    sessions: list[Session] = []
    seen = Counter()
    for i, row in enumerate(t_sessions.rows[1:], start=1):
        c = [x.text.strip() for x in row.cells]
        if not c[0]:
            continue
        module, groups, size, staff, dur, kind = c[:6]
        kind = kind.title()
        seen[(module, kind)] += 1
        sid = f"{module}-{kind[:3].upper()}{seen[(module, kind)]}"
        s = Session(id=sid, module=module, kind=kind, groups=_split(groups),
                    size=int(size), staff=_split(staff), duration=int(dur), source_row=i)
        sessions.append(s)

    # duplicate (module, kind) rows are legitimate (e.g. two lab streams) but worth flagging
    for (m, k), n in seen.items():
        if n > 1:
            issues.append(Issue("info", "DUPLICATE_ROW",
                                f"{m} has {n} separate {k} rows; treated as {n} distinct weekly sessions.", m))

    # ---- rooms ---------------------------------------------------------
    names = [x.text.strip() for x in t_rooms.rows[0].cells[1:]]
    caps = [int(x.text.strip()) for x in t_rooms.rows[1].cells[1:]]
    rooms = [Room(n, c) for n, c in zip(names, caps)]
    types_file = Path(path).parent / "room_types.json"
    if types_file.exists():  # optional override: {"N424": ["Lab", "Tutorial"], ...}
        import json
        kinds = json.loads(types_file.read_text())
        for r in rooms:
            r.kinds = kinds.get(r.name, r.kinds)
    else:
        issues.append(Issue("info", "ROOM_TYPES_UNSPECIFIED",
                            "Dataset gives no room types; every room is assumed suitable for lectures, labs and "
                            "tutorials (add data/room_types.json to restrict)."))

    # ---- published slot table -------------------------------------------
    slot_table: dict[int, list[str]] = {}
    header = [x.text.strip() for x in t_slots.rows[0].cells]
    for col, h in enumerate(header[1:], start=1):
        dur = int(re.match(r"(\d+)", h).group(1))
        slot_table[dur] = []
        for row in t_slots.rows[1:]:
            txt = row.cells[col].text.strip()
            if not txt:
                continue
            m = _TIME.search(txt)
            if not m:
                issues.append(Issue("warning", "SLOT_UNPARSEABLE", f"Could not parse slot '{txt}'"))
                continue
            h0, h1 = int(m.group(1)), int(m.group(3))
            if h1 - h0 != dur:
                issues.append(Issue("warning", "SLOT_TABLE_TYPO",
                                    f"{dur}h slot '{txt}' spans {h1 - h0}h; interpreted as {h0}:00–{h0 + dur}:00."))
            slot_table[dur].append(f"{h0:02d}:00")

    # ---- derived data-quality checks --------------------------------------
    max_cap = max(r.capacity for r in rooms)
    for s in sessions:
        if s.size > max_cap:
            issues.append(Issue("warning", "OVERSIZE_SESSION",
                                f"{s.label} has {s.size} students but the largest room seats {max_cap}; "
                                f"solver will book a combined multi-room allocation (e.g. lecture relay).", s.id))
        if s.duration not in slot_table:
            issues.append(Issue("warning", "NO_PUBLISHED_SLOT",
                                f"{s.label} lasts {s.duration}h but the slot table has no {s.duration}h column; "
                                f"any start that ends by {DAY_END}:00 is allowed.", s.id))
        if s.duration > DAY_END - DAY_START:
            issues.append(Issue("error", "TOO_LONG", f"{s.label} cannot fit in a teaching day.", s.id))
        if s.kind not in ("Lecture", "Lab", "Tutorial"):
            issues.append(Issue("warning", "UNKNOWN_TYPE", f"Unknown session type '{s.kind}'.", s.id))

    return Dataset(sessions=sessions, rooms=rooms, slot_table=slot_table, issues=issues)
