"""Retrieval layer for agentic RAG.

Indexes (a) policy/knowledge markdown in ./knowledge and (b) facts generated from the dataset and the
current timetable (one chunk per module, staff member, student group and room). Retrieval is a small,
dependency-free TF-IDF ranker; replace `Retriever` with a vector store (pgvector, Chroma…) in production.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from .model import DAYS, Assignment, Dataset

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
_tok = re.compile(r"[a-z0-9]+")


def tokenize(t: str) -> list[str]:
    return _tok.findall(t.lower())


class Retriever:
    def __init__(self):
        self.docs: list[dict] = []
        self._df = Counter()

    def add(self, doc_id: str, text: str, source: str):
        toks = tokenize(text)
        self.docs.append({"id": doc_id, "text": text, "source": source, "tf": Counter(toks), "n": len(toks) or 1})
        self._df.update(set(toks))

    STOP = {"a", "an", "the", "is", "are", "in", "on", "at", "of", "for", "to", "and", "or", "what", "when",
            "where", "which", "who", "does", "do", "did", "my", "i", "me", "there", "any", "with", "how", "many",
            "much", "it", "be", "this", "that", "can", "will", "about", "have", "has", "from", "by", "as"}

    def entities(self) -> set[str]:
        if not hasattr(self, "_ents") or self._ents_n != len(self.docs):
            self._ents = {d["id"].split(":", 1)[1].upper() for d in self.docs if ":" in d["id"]}
            self._ents_n = len(self.docs)
        return self._ents

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = [t for t in tokenize(query) if t not in self.STOP]
        ents = self.entities()
        N = len(self.docs) or 1
        scored = []
        for d in self.docs:
            s = sum((d["tf"][t] / d["n"]) * math.log(1 + N / (1 + self._df[t])) for t in q if t in d["tf"])
            # exact identifier boost (module codes, staff initials, rooms)
            s += sum(0.5 for t in q if t.upper() in ents and re.search(rf"\b{re.escape(t.upper())}\b", d["text"]))
            # the chunk *about* a named entity outranks chunks that merely mention it
            ent = d["id"].split(":", 1)[-1].upper()
            if ":" in d["id"] and any(t.upper() == ent for t in q):
                s += 5
            if s > 0:
                scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        return [{"id": d["id"], "source": d["source"], "score": round(s, 3), "text": d["text"]} for s, d in scored[:k]]


def build_index(ds: Dataset, assignments: list[Assignment] | None = None) -> Retriever:
    r = Retriever()
    if KNOWLEDGE_DIR.exists():
        for p in sorted(KNOWLEDGE_DIR.glob("*.md")):
            for i, chunk in enumerate(re.split(r"\n(?=## )", p.read_text())):
                r.add(f"{p.stem}#{i}", chunk.strip(), f"knowledge/{p.name}")
    where = {a.session_id: a for a in (assignments or [])}

    def fmt(sid):
        a = where.get(sid)
        if not a:
            return "unscheduled"
        return f"{DAYS[a.day]} {a.start:02d}:00-{a.end:02d}:00 in {'+'.join(a.rooms)}"

    for mod in ds.modules:
        ss = [s for s in ds.sessions if s.module == mod]
        lines = [f"Module {mod}: groups {', '.join(ss[0].groups)}; {ss[0].size} students."]
        for s in ss:
            lines.append(f"- {s.id} {s.kind} {s.duration}h, staff {', '.join(s.staff)}: {fmt(s.id)}")
        r.add(f"module:{mod}", "\n".join(lines), "dataset")
    for p in ds.staff:
        ss = [s for s in ds.sessions if p in s.staff]
        hrs = sum(s.duration for s in ss)
        lines = [f"Staff {p} teaches {len(ss)} sessions ({hrs} contact hours/week)."]
        lines += [f"- {s.label} ({s.id}): {fmt(s.id)}" for s in ss]
        r.add(f"staff:{p}", "\n".join(lines), "dataset")
    for g in ds.groups:
        ss = [s for s in ds.sessions if g in s.groups]
        lines = [f"Student group {g} attends {len(ss)} sessions ({sum(s.duration for s in ss)} h/week)."]
        lines += [f"- {s.label} ({s.id}): {fmt(s.id)}" for s in ss]
        r.add(f"group:{g}", "\n".join(lines), "dataset")
    for room in ds.rooms:
        used = [a for a in where.values() if room.name in a.rooms]
        hrs = sum(a.duration for a in used)
        r.add(f"room:{room.name}", f"Room {room.name} seats {room.capacity}; booked {hrs}h/week across "
                                   f"{len(used)} sessions.", "dataset")
    return r
