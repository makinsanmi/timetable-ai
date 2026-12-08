"""Feedback-learning agent (LangGraph).

Users rate assistant answers (1-5 with optional comment). This agent turns that feedback into concrete,
auditable changes to how the assistant behaves:

  load -> analyse -> distill_lessons (LLM) -> adapt -> record -> END

  * analyse:          satisfaction by persona, model and tool; complaint themes from comments
  * distill_lessons:  the LLM proposes general rules from low-rated answers (comments are delimited and treated as
                      untrusted); stored as *pending* in ("lessons", "global"). An admin approves each one before it
                      is added to the assistant's prompt, so a user cannot plant rules through comments
  * adapt:            rule-based capability changes with bounds:
                        - "wrong / missing" complaints from >= 2 users -> retrieve more passages, one more rewrite
                        - "too long / verbose" complaints            -> append a brevity lesson
                        - a tool used in >= 60% of low-rated answers -> flagged for admin review
  * record:           every change goes to the learning log shown in the admin UI; feedback marked processed
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .memory import add_lesson, lessons
from .prompts import LESSON_PROMPT

THEMES = {
    "accuracy": r"\b(wrong|incorrect|inaccurate|not right|false|mistake|hallucinat|made up)\b",
    "missing": r"\b(missing|not found|couldn'?t find|didn'?t find|incomplete|no answer)\b",
    "verbose": r"\b(too long|verbose|wordy|shorter|too much)\b",
    "unclear": r"\b(confusing|unclear|jargon|hard to understand)\b",
    "slow": r"\b(slow|took too long)\b",
}


class LearnState(TypedDict, total=False):
    rows: list
    stats: dict
    new_lessons: list
    changes: list


def build_learning_graph(ctx, store, llm_call=None):
    def load(st: LearnState):
        return {"rows": ctx.db.q("SELECT * FROM feedback WHERE processed=0 ORDER BY ts"), "changes": []}

    def analyse(st: LearnState):
        rows = st["rows"]
        by = {k: defaultdict(list) for k in ("persona", "model")}
        tool_low, tool_all = Counter(), Counter()
        themes = Counter()
        for r in rows:
            for k in by:
                by[k][r[k] or "?"].append(r["rating"])
            tools = json.loads(r["tools"] or "[]")
            tool_all.update(set(tools))
            if r["rating"] <= 2:
                tool_low.update(set(tools))
                for name, rx in THEMES.items():
                    if re.search(rx, (r["comment"] or "").lower()):
                        themes[name] += 1
        low = [r for r in rows if r["rating"] <= 2]
        stats = {"n": len(rows), "low": len(low),
                 "avg": round(sum(r["rating"] for r in rows) / len(rows), 2) if rows else None,
                 "by_persona": {k: round(sum(v) / len(v), 2) for k, v in by["persona"].items()},
                 "by_model": {k: round(sum(v) / len(v), 2) for k, v in by["model"].items()},
                 "themes": dict(themes),
                 "tool_low_share": {t: round(tool_low[t] / len(low), 2) for t in tool_low} if low else {},
                 "tool_uses": dict(tool_all)}
        return {"stats": stats}

    def distill_lessons(st: LearnState):
        low = [r for r in st["rows"] if r["rating"] <= 2]
        if not low or not llm_call:
            return {"new_lessons": []}
        existing = "\n".join(f"- {x['text']}" for x in lessons(store, "all")) or "(none)"
        ex = "\n\n".join(f"<example n={n}>\nQ: {r['question'][:300]}\nA: {r['answer'][:500]}\nRating: {r['rating']}/5\n"
                         f"Comment: {(r['comment'] or '-')[:300]}\n</example>" for n, r in enumerate(low[:12], 1))
        out = llm_call(LESSON_PROMPT.format(existing=existing, examples=ex), "feedback_lessons")
        new = []
        for ln in out.splitlines():
            if not ln.strip().upper().startswith("RULE:"):
                continue
            rule, _, ex_part = ln.split(":", 1)[1].partition("|")
            cited = {int(n) for n in re.findall(r"\d+", ex_part)} & set(range(1, min(12, len(low)) + 1))
            if rule.strip() and len(cited) >= 2:  # evidence = the examples the model says support the rule
                new.append({"text": rule.strip()[:200], "evidence": len(cited)})
        return {"new_lessons": new[:3]}

    def adapt(st: LearnState):
        changes = []
        stats = st["stats"]
        for ls in st.get("new_lessons", []):  # proposed only: an admin approves before it reaches any prompt
            add_lesson(store, ls["text"], ls["evidence"], status="pending")
            changes.append({"type": "lesson_proposed", "detail": ls["text"]})
        th = stats["themes"]
        rag = dict(ctx.dev("rag") or {})
        users_complaining = len({r["username"] for r in st["rows"] if r["rating"] <= 2})
        if th.get("accuracy", 0) + th.get("missing", 0) >= 2 and users_complaining >= 2:
            new_k, new_rw = min(8, int(rag.get("k", 5)) + 1), min(2, int(rag.get("max_rewrites", 1)) + 1)
            if (new_k, new_rw) != (rag.get("k"), rag.get("max_rewrites")):
                changes.append({"type": "rag", "detail": f"retrieval k {rag.get('k')}->{new_k}, "
                                                         f"max rewrites {rag.get('max_rewrites')}->{new_rw}"})
                rag.update(k=new_k, max_rewrites=new_rw)
                ctx.db.set_setting("rag", rag, "learning-agent")
        if th.get("verbose", 0) >= 2:
            text = "Lead with the direct answer before any detail; keep within the length the response style allows."
            if text not in [x["text"] for x in lessons(store, "all")]:
                add_lesson(store, text, th["verbose"], status="pending")
                changes.append({"type": "lesson_proposed", "detail": text})
        for tool, share in stats.get("tool_low_share", {}).items():
            if share >= 0.6 and stats["low"] >= 3:
                changes.append({"type": "tool_review", "detail": f"{tool} appears in {share:.0%} of low-rated "
                                                                 f"answers: review its description or output"})
        if stats["by_persona"]:
            best = max(stats["by_persona"], key=stats["by_persona"].get)
            changes.append({"type": "insight", "detail": f"best-rated persona so far: {best} "
                                                         f"({stats['by_persona'][best]}/5)"})
        return {"changes": changes}

    def record(st: LearnState):
        ids = [r["id"] for r in st["rows"]]
        if ids:
            ctx.db.x(f"UPDATE feedback SET processed=1 WHERE id IN ({','.join('?' * len(ids))})", ids)
        log = ctx.db.get_setting("learning_log", []) or []
        log.append({"ts": time.time(), "feedback_items": len(ids), "stats": st["stats"], "changes": st["changes"]})
        ctx.db.set_setting("learning_log", log[-50:], "learning-agent")
        return {}

    g = StateGraph(LearnState)
    for n, f in [("load", load), ("analyse", analyse), ("distill_lessons", distill_lessons), ("adapt", adapt),
                 ("record", record)]:
        g.add_node(n, f)
    g.set_entry_point("load")
    g.add_conditional_edges("load", lambda s: "analyse" if s["rows"] else END, ["analyse", END])
    g.add_edge("analyse", "distill_lessons")
    g.add_edge("distill_lessons", "adapt")
    g.add_edge("adapt", "record")
    g.add_edge("record", END)
    return g.compile()


def record_feedback(db, username, thread_id, message_id, rating, comment, question, answer, tools, model, persona):
    """One rating per user per answer; comments are capped and PII-redacted before storage."""
    from .guard import Guard
    if db.q("SELECT 1 FROM feedback WHERE username=? AND message_id=?", (username, message_id)):
        return False
    comment = Guard().redact((comment or "")[:300])
    db.x("INSERT INTO feedback (ts,username,thread_id,message_id,rating,comment,question,answer,tools,model,persona)"
         " VALUES (?,?,?,?,?,?,?,?,?,?,?)", (time.time(), username, thread_id, message_id, int(rating), comment,
                                             question, answer, json.dumps(tools), model, persona))
    return True
