"""Ask an LLM to critique this application (usability, security, prompt engineering).

    python -m timetabler.ai.critique [--model claude-opus-5-5]
or Developer settings -> Evaluation & critique -> "Run critique now".

The material sent to the model is the real source of the parts that matter (prompts, guard, auth, assistant graph,
plugins, UI) plus a short architecture summary, so the critique is grounded in what exists. No secrets, user data or
databases are included. Output: docs/CRITIQUE.md.
"""
from __future__ import annotations

import argparse
import time

from .db import ROOT
from .llm import text_of
from .prompts import CRITIQUE_PROMPT

FILES = ["timetabler/ai/prompts.py", "timetabler/ai/memory.py", "timetabler/ai/guard.py", "timetabler/ai/auth.py",
         "timetabler/ai/assistant_graph.py", "timetabler/ai/rag.py", "timetabler/ai/feedback.py",
         "timetabler/plugins/__init__.py", "timetabler/plugins/change_tools.py", "timetabler/plugins/external_tools.py",
         "streamlit_app.py"]

SUMMARY = """RGU School of Computing timetable assistant. Users: students, lecturers (staff), the Timetabling Office,
admins. Streamlit UI with sign-in. User pages: My timetable (grid), Assistant (chat with star ratings, approval cards,
'How I found this' tool trace, per-answer tokens and cost), Help guide (chatbot grounded in a written guide, offline
FAQ fallback), My profile (persona formal/friendly/concise, group/staff code, per-user tool toggles, view/delete
long-term memories), My usage. Office: re-solve (7 scheduling agents on LangGraph + OR-Tools CP-SAT, LLM summary,
human publish step), what-if. Admin-only Developer settings: model choice (Claude/OpenAI/Gemini/Ollama), generation
settings, system prompt, tool allow-list, plugins (drop-in Python files and declarative HTTP tools on an allow-listed
host list), guard settings, RAG settings, enrichment agent, feedback-learning agent, usage dashboard, LangSmith,
traces, evaluation. Memory: LangGraph SqliteSaver (per-thread short-term) and SqliteStore (per-user facts and global
lessons learned from feedback)."""


def material() -> str:
    parts = [SUMMARY]
    for f in FILES:
        p = ROOT / f
        if p.exists():
            parts.append(f"\n===== {f} =====\n{p.read_text()}")
    return "\n".join(parts)


def run_critique(ctx, username: str = "admin", model: str | None = None, out_name: str = "CRITIQUE.md") -> str:
    # Long input + long review: stream (avoids long-request timeouts) with a generous token budget so the
    # model's thinking cannot use up the whole budget before it writes the review.
    override = {"effort": "medium", "max_tokens": 24000, "timeout_s": 900}
    if model:
        override["model"] = model
    m = ctx.chat_model(override)
    resp = None
    for chunk in m.stream(CRITIQUE_PROMPT.format(material=material())):
        resp = chunk if resp is None else resp + chunk
    ctx.tracker(username, "critique", override.get("model"))(resp, "critique")
    text = text_of(resp)
    if not text.strip():
        raise RuntimeError(f"The model returned no review text (stop reason: "
                           f"{(resp.response_metadata or {}).get('stop_reason')}). Try again or raise max_tokens.")
    out = (f"# LLM critique of the application\n\nReviewer model: `{ctx.llm_settings(override).model}` · "
           f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}\n\nPrompt: `CRITIQUE_PROMPT` in "
           f"timetabler/ai/prompts.py, with the source of {len(FILES)} files as material.\n\n---\n\n{text}\n")
    (ROOT / "docs" / out_name).write_text(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="CRITIQUE.md", help="file name under docs/")
    a = ap.parse_args()
    import tempfile
    from pathlib import Path

    from .context import AppContext
    from .db import AppDB
    ctx = AppContext(app_db=AppDB(Path(tempfile.mkdtemp()) / "critique.db"))
    print(run_critique(ctx, "cli", a.model, a.out))


if __name__ == "__main__":
    main()
