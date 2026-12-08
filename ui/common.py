"""Shared Streamlit helpers: cached app context, current user, timetable grid rendering."""
from __future__ import annotations

import html
import os

import streamlit as st

from timetabler.ai.assistant_graph import AssistantRunner
from timetabler.ai.auth import Auth
from timetabler.ai.context import AppContext
from timetabler.model import DAYS, HOURS

TYPE_COLOURS = {"Lecture": ("#1240e0", "#ffffff"), "Lab": ("#dfe6ff", "#0b2a9a"), "Tutorial": ("#ffb400", "#111111")}


def load_secrets():
    """Streamlit secrets -> environment variables read by the SDKs (never shown in the UI)."""
    try:
        for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "LANGSMITH_API_KEY", "OLLAMA_HOST"):
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:
        pass


@st.cache_resource(show_spinner="Starting the timetable agents…")
def app():
    ctx = AppContext()
    auth = Auth(ctx.db)
    auth.ensure_demo_users()
    return ctx, auth, AssistantRunner(ctx)


def user() -> dict | None:
    u = st.session_state.get("user")
    if u:
        _, auth, _ = app()
        fresh = auth.user(u["username"])  # pick up profile changes
        st.session_state.user = fresh
        return fresh
    return None


def require_role(*roles):
    u = user()
    if not u or (u["role"] not in roles and u["role"] != "admin"):
        st.error("You don't have access to this page.")
        st.stop()
    return u


def grid_html(sess: dict, lanes, highlight: str | None = None) -> str:
    """lanes: [(label, sublabel, [Assignment])]. Hours are columns; sessions span their duration."""
    e = html.escape
    out = [f'<div style="overflow-x:auto"><div style="display:grid;grid-template-columns:80px repeat({len(HOURS)},'
           f'minmax(95px,1fr));min-width:860px;border-top:1px solid #d6dcec;font-family:sans-serif">', "<div></div>"]
    out += [f'<div style="font-size:12px;color:#777;padding:3px 6px;border-left:1px solid #d6dcec">{h:02d}:00</div>'
            for h in HOURS]
    for i, (label, sub, items) in enumerate(lanes):
        row = i + 2
        out.append(f'<div style="grid-row:{row};padding:6px;border-top:1px solid #d6dcec;font-weight:600;'
                   f'font-size:14px">{e(label)}<br><span style="font-weight:400;font-size:11px;color:#777">'
                   f'{e(sub)}</span></div>')
        for j, h in enumerate(HOURS):
            bg = "repeating-linear-gradient(135deg,transparent 0 6px,#eef2ff 6px 8px)" if h == 12 else "none"
            out.append(f'<div style="grid-row:{row};grid-column:{j + 2};border-top:1px solid #d6dcec;'
                       f'border-left:1px solid #d6dcec;min-height:56px;background:{bg}"></div>')
        for a in items:
            s = sess[a.session_id]
            bgc, fg = TYPE_COLOURS.get(s.kind, ("#ddd", "#000"))
            op = "0.2" if highlight and s.module != highlight else "1"
            outline = "outline:2px dashed #e8251a;outline-offset:-2px;" if len(a.rooms) > 1 else ""
            out.append(
                f'<div title="{e(s.id)}" style="grid-row:{row};grid-column:{a.start - HOURS[0] + 2}/span {s.duration};'
                f'margin:3px;border-radius:5px;padding:4px 6px;font-size:12px;line-height:1.25;background:{bgc};'
                f'color:{fg};opacity:{op};{outline}overflow:hidden;z-index:1"><b>{e(s.module)}</b> {e(s.kind)}<br>'
                f'{e("+".join(a.rooms))} · {e(", ".join(s.groups))}<br>{e(", ".join(s.staff))}</div>')
    out.append("</div></div>")
    return "".join(out)


LEGEND = ("Blue = lecture · pale blue = lab · amber = tutorial · hatched = lunch hour · "
          "red dashed = two rooms booked together")


def week_lanes(assignments, match):
    items = [a for a in assignments if match(a)]
    return items, [(d, "", [a for a in items if a.day == di]) for di, d in enumerate(DAYS)]


def graph_dot(compiled) -> str:
    """Graphviz DOT for a compiled LangGraph (rendered by st.graphviz_chart, no external CDN needed)."""
    g = compiled.get_graph()
    out = ['digraph G {', 'rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", '
           'fontname="Helvetica", fontsize=11]; edge [fontname="Helvetica", fontsize=9];']
    for nid, n in g.nodes.items():
        shape = ', shape=oval, fillcolor="#1240e0", fontcolor=white' if nid in ("__start__", "__end__") else ""
        label = nid.strip("_")
        out.append(f'"{nid}" [label="{label}"{shape}];')
    for e in g.edges:
        style = ' [style=dashed]' if e.conditional else ""
        out.append(f'"{e.source}" -> "{e.target}"{style};')
    out.append("}")
    return "\n".join(out)


_MODEL_ERRORS = [
    (("credit balance", "billing", "insufficient_quota", "exceeded your current quota"),
     "The AI service has run out of credit, so the assistant can't answer right now.",
     "Add credit to the provider account (for Anthropic: console.anthropic.com → Plans & Billing), "
     "or choose another provider in Developer settings → Model."),
    (("authentication", "invalid x-api-key", "invalid api key", "incorrect api key", "401", "api_key"),
     "The AI service rejected the API key.",
     "Check the key in .streamlit/secrets.toml (or the environment), then restart the app."),
    (("rate limit", "rate_limit", "429", "too many requests"),
     "The AI service is getting too many requests. Please wait a minute and try again.", ""),
    (("overloaded", "529", "503", "service unavailable"),
     "The AI service is busy right now. Please try again in a moment.", ""),
    (("not_found", "model not found", "does not exist", "404"),
     "The chosen AI model isn't available.",
     "Choose another model in Developer settings → Model."),
    (("timed out", "timeout", "connection", "connecterror"),
     "Couldn't reach the AI service (network problem or timeout). Please try again.",
     "Check the server's internet access and the timeout in Developer settings → Model."),
]


def model_error_message(e: Exception, role: str) -> str:
    """Plain-language explanation of a model/provider error. Admins also get the fix and a short detail."""
    import re
    raw = f"{type(e).__name__}: {e}"
    low = raw.lower()
    for needles, msg, fix in _MODEL_ERRORS:
        if any(n in low for n in needles):
            break
    else:
        msg, fix = f"Sorry, something went wrong reaching the AI model ({type(e).__name__}). Please try again.", ""
    if role == "admin":
        detail = re.sub(r"(sk-[A-Za-z0-9_\-]{6})[A-Za-z0-9_\-]+", r"\1…", raw)[:300]
        return f"{msg} {fix}\n\nDetail: {detail}".replace("  ", " ")
    return msg + (" Please tell an administrator." if fix else "")

