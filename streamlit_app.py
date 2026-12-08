"""RGU Timetable Assistant: Streamlit front end for the agentic timetabling system.

Run locally:   streamlit run streamlit_app.py
Secrets:       put ANTHROPIC_API_KEY (and optionally OPENAI_API_KEY, GOOGLE_API_KEY, LANGSMITH_API_KEY) in
               .streamlit/secrets.toml or environment variables. They are never shown in the UI.

Pages for everyone: My timetable, Assistant, Help guide, My profile, My usage.
Timetabling Office: Timetable tools (re-solve with review/publish, what-if).
Admin only: Developer settings (model, generation settings, system prompt, tools/plugins, guard, RAG,
observability, learning agent, usage and costs, evaluation and critique). These are kept apart from the user
pages on purpose: most users don't need to know anything about LLMs.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from timetabler.ai.db import ROOT
from timetabler.ai.feedback import build_learning_graph, record_feedback
from timetabler.ai.guard import Guard
from timetabler.ai.help import GUIDE, help_answer
from timetabler.ai.llm import MODELS, LLMSettings, available, model_info
from timetabler.ai.memory import approve_lesson, delete_lesson, forget_user_memory, lessons, user_memories
from timetabler.ai.prompts import CORE_RULES, DEFAULT_SYSTEM_PROMPT, PERSONAS
from timetabler.ai.rag import simple_llm_call
from timetabler.model import DAYS, HOURS, Scenario
from timetabler.plugins import DEFAULT_HTTP_ALLOWLIST, ToolEnv, catalogue, discover
from ui.common import (LEGEND, app, graph_dot, grid_html, load_secrets, model_error_message, require_role,
                       user, week_lanes)

st.set_page_config(page_title="RGU Timetable Assistant", page_icon="📅", layout="wide")
load_secrets()
ctx, auth, runner = app()
REVIEW_DB = str(ROOT / "data" / "pipeline_review.db")


def helper_llm(username: str, purpose_thread: str):
    return simple_llm_call(ctx.chat_model({"effort": "low", "max_tokens": 1500, "temperature": 0}),
                           ctx.tracker(username, purpose_thread))


def money(x):
    return f"${x:,.4f}" if x < 1 else f"${x:,.2f}"


# =====================================================================================================  sign in
def page_login():
    st.title("📅 RGU Timetable Assistant")
    st.caption("School of Computing timetable: see your week, ask questions, test changes.")
    t1, t2 = st.tabs(["Sign in", "Create an account"])
    with t1:
        with st.form("login"):
            un = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary"):
                try:
                    u = auth.login(un.strip(), pw)
                except PermissionError as e:
                    st.error(str(e))
                    u = None
                else:
                    if u:
                        st.session_state.user = u
                        st.rerun()
                    st.error("Wrong username or password.")
        if os.environ.get("TT_DEMO") == "1":
            with st.expander("Demo accounts"):
                st.markdown("`student` (CS4 student) · `mz` (lecturer) · `office` (Timetabling Office): password "
                            "`<username>-demo-2026` unless `TT_<NAME>_PASSWORD` was set.  \n"
                            "`admin`: the password in `TT_ADMIN_PASSWORD`, or the one generated at first start in "
                            "`data/initial_admin_password.txt` (you must change it when you first sign in).")
    with t2:
        st.caption("Students can create their own account. Staff accounts are set up by the administrator, "
                   "so nobody can sign up as a lecturer they are not.")
        with st.form("register"):
            un = st.text_input("Choose a username (letters and numbers)")
            name = st.text_input("Your name", max_chars=60)
            grp = st.selectbox("Student group", [""] + ctx.ds.groups)
            pw = st.text_input("Password (8+ characters)", type="password")
            pw2 = st.text_input("Repeat password", type="password")
            if st.form_submit_button("Create account"):
                try:
                    if pw != pw2:
                        raise ValueError("The passwords don't match.")
                    auth.create_user(un.strip(), pw, name.strip() or un, "student", {"group": grp or None})
                    st.session_state.user = auth.login(un.strip(), pw)
                    st.rerun()
                except (ValueError, PermissionError) as e:
                    st.error(str(e))


def page_change_password():
    u = user()
    st.title("Choose a new password")
    st.info("Your account still has its first-start password. Choose your own before continuing.")
    with st.form("firstpw"):
        new = st.text_input("New password (8+ characters)", type="password")
        new2 = st.text_input("Repeat it", type="password")
        if st.form_submit_button("Save", type="primary"):
            try:
                if new != new2:
                    raise ValueError("The passwords don't match.")
                auth.set_password(u["username"], new)
                st.rerun()
            except ValueError as e:
                st.error(str(e))


# =====================================================================================================  timetable
def page_timetable():
    u = user()
    prof = u["profile"]
    sess = {s.id: s for s in ctx.ds.sessions}
    run = ctx.current_run()
    A = ctx.assignments()
    st.title("My timetable")
    if not run:
        st.warning("No timetable has been published yet.")
        return
    mine = ("Group", prof["group"]) if prof.get("group") else ("Staff", prof["staff_code"]) if prof.get(
        "staff_code") else ("Whole school", None)
    c1, c2, c3 = st.columns([1.2, 1.5, 1.3])
    kinds = ["Group", "Staff", "Room", "Whole school"]
    kind = c1.selectbox("Show", kinds, index=kinds.index(mine[0]))
    opts = {"Group": ctx.ds.groups, "Staff": ctx.ds.staff, "Room": [r.name for r in ctx.ds.rooms]}.get(kind, [])
    who = c2.selectbox(kind, opts, index=opts.index(mine[1]) if mine[1] in opts else 0) if opts else None
    hl = c3.selectbox("Highlight a module", ["(none)"] + ctx.ds.modules)
    hl = None if hl == "(none)" else hl
    if kind == "Whole school":
        lanes = []
        for g in ctx.ds.groups:
            items = [a for a in A if g in sess[a.session_id].groups]
            for di, d in enumerate(DAYS):
                lanes.append((f"{d}", g, [a for a in items if a.day == di]))
        items = A
    else:
        match = {"Group": lambda a: who in sess[a.session_id].groups,
                 "Staff": lambda a: who in sess[a.session_id].staff,
                 "Room": lambda a: who in a.rooms}[kind]
        items, lanes = week_lanes(A, match)
    hours = sum(sess[a.session_id].duration for a in items)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Classes this week", len(items))
    m2.metric("Teaching hours", hours)
    m3.metric("Busiest day", max(DAYS, key=lambda d: sum(1 for a in items if DAYS[a.day] == d)) if items else "-")
    if u["role"] in ("office", "admin"):
        m4.metric("Timetable quality", f"{run['score']:.1f}/100", help="Score from the evaluation agent")
    else:
        m4.metric("Free hours (09:00-17:00)", 40 - hours if kind != "Whole school" else "-")
    st.markdown(grid_html(sess, lanes, hl), unsafe_allow_html=True)
    st.caption(LEGEND + f" · Published version {run['id']}")
    with st.expander("List view and download"):
        df = pd.DataFrame([{"Day": DAYS[a.day], "Start": f"{a.start:02d}:00", "End": f"{a.end:02d}:00",
                            "Module": sess[a.session_id].module, "Type": sess[a.session_id].kind,
                            "Room": "+".join(a.rooms), "Groups": ", ".join(sess[a.session_id].groups),
                            "Staff": ", ".join(sess[a.session_id].staff)}
                           for a in sorted(items, key=lambda a: (a.day, a.start))])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), f"timetable-{who or 'school'}.csv")


# =====================================================================================================  assistant
EXAMPLES = {"student": ["When am I free on Thursday afternoon?", "Where is my CM2003 lecture?",
                        "Are there any bank holidays this term?"],
            "staff": ["What am I teaching on Monday?", "What happens if I'm away on Friday morning?",
                      "Find an empty room for 40 people on Wednesday at 2pm"],
            "office": ["Move CM2003 Tutorial to a better slot for CS2", "Which rooms are used least?",
                       "Will the weather affect Friday's labs?"]}


def _new_thread():
    st.session_state.thread_id = ctx.new_thread_id()


def show_costs(u) -> bool:
    v = u["profile"].get("show_costs")
    return v if v is not None else u["role"] in ("office", "admin")


def page_assistant():
    u = user()
    if "thread_id" not in st.session_state:
        _new_thread()
    tid = st.session_state.thread_id

    with st.sidebar:
        st.button("➕ New conversation", on_click=_new_thread, use_container_width=True)
        threads = runner.threads(u["username"])
        if threads:
            st.caption("Earlier conversations")
            for t in threads[:8]:
                if st.button(("• " if t["thread_id"] == tid else "") + (t["title"] or "Conversation")[:38],
                             key=f"th-{t['thread_id']}", use_container_width=True):
                    st.session_state.thread_id = t["thread_id"]
                    st.rerun()

    persona = u["profile"].get("persona", "friendly")
    st.title("Ask the assistant")
    st.caption(f"Answering in a **{PERSONAS[persona]['label']}** style (change it in My profile). "
               "Answers come from the live timetable and the university's rules. "
               "For help using this app, see the Help guide.")

    ok, why = available(ctx.llm_settings().model)
    if not ok:
        st.error("The assistant isn't configured yet. Ask your administrator to add an AI model key. "
                 "You can still use My timetable and the Help guide.")
        if u["role"] == "admin":
            st.caption(f"Admin: {why}")
        return

    msgs = runner.transcript(tid)
    for i, m in enumerate(msgs):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                _answer_extras(u, tid, m, msgs[i - 1]["content"] if i else "")
    pend = runner.pending(u, tid)   # from the checkpoint, so it survives reloads
    if pend:
        _approval_card(u, tid, pend)

    if not msgs:
        st.write("Try asking:")
        cols = st.columns(3)
        for c, q in zip(cols, EXAMPLES.get(u["role"] if u["role"] in EXAMPLES else "office", [])):
            if c.button(q, use_container_width=True):
                st.session_state.queued = q
                st.rerun()

    hint = "Approve or reject the proposal above, or type to cancel it…" if pend else \
        "Ask about classes, rooms, free time, changes…"
    q = st.chat_input(hint)
    q = q or st.session_state.pop("queued", None)
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"), st.spinner("Thinking…"):
            try:
                runner.ask(u, tid, q, persona)
            except Exception as e:
                st.error(model_error_message(e, u["role"]))
                return
        st.rerun()


def _approval_card(u, tid, pend):
    p = pend.get("proposal", {})
    with st.container(border=True):
        st.subheader("✋ Your approval is needed")
        st.write(f"**{p.get('label', p.get('session'))}**: {p.get('students', '?')} students · groups "
                 f"{', '.join(p.get('groups', []))} · staff {', '.join(p.get('staff', []))}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Now", p.get("from", "?"))
        c2.metric("Proposed", p.get("to", "?"))
        if p.get("score_before") is not None:
            c3.metric("Quality score", f"{p['score_after']:.1f}", f"{p['score_after'] - p['score_before']:+.1f}")
        if p.get("kpi_changes"):
            st.dataframe(pd.DataFrame([{"measure": k.replace("_", " "), "now": v[0], "after the move": v[1]}
                                       for k, v in p["kpi_changes"].items()]), hide_index=True,
                         use_container_width=True)
        st.success("Checked by the solver: all hard rules pass. Approving publishes the change immediately as a "
                   "new timetable version (with an audit record); everyone sees it.")
        st.caption("The assistant's reason (written by the AI, not verified):")
        st.text(str(p.get("reason", ""))[:500])   # plain text: model-written, never rendered as Markdown
        note = st.text_input("Note for the audit log (optional)", key=f"note-{tid}")
        a, b = st.columns(2)
        for col, approved, label in ((a, True, "✅ Approve and publish"), (b, False, "❌ Reject")):
            if col.button(label, key=f"{label}-{tid}", type="primary" if approved else "secondary",
                          use_container_width=True):
                with st.spinner("Applying…" if approved else "Cancelling…"):
                    try:
                        runner.resume(u, tid, approved, note)
                    except Exception as e:
                        st.error(model_error_message(e, u["role"]))
                        return
                st.rerun()


def _answer_extras(u, tid, m, question):
    meta = runner.answer_meta(m["id"]) if m.get("id") else None
    if meta:
        bits = [f"{meta['seconds']}s"]
        if meta["usage"]["calls"] and show_costs(u):
            bits.append(f"{meta['usage']['input_tokens'] + meta['usage']['output_tokens']:,} tokens · "
                        f"{money(meta['usage']['cost_usd'])}")
        st.caption(" · ".join(bits))
        if meta["steps"] and u["profile"].get("show_tool_steps", True):
            with st.expander(f"How I found this ({len(meta['steps'])} step{'s' * (len(meta['steps']) > 1)})"):
                for s in meta["steps"]:
                    st.markdown(f"**{s['tool']}** `{json.dumps(s['args'])[:200]}`")
                    st.code(s["result"][:600], language=None)
    key = f"fb-{m['id']}"
    if ctx.db.q("SELECT 1 FROM feedback WHERE username=? AND message_id=?", (u["username"], m["id"])):
        st.caption("Thanks for the rating.")
        return
    stars = st.feedback("stars", key=key)
    if stars is not None:
        hint = " (was something blocked by mistake? say so)" if meta and meta.get("blocked") else ""
        comment = st.text_input(f"What could be better? (optional){hint}", key=f"{key}-c", max_chars=300)
        if st.button("Send rating", key=f"{key}-s"):
            record_feedback(ctx.db, u["username"], tid, m["id"], stars + 1, comment, question, m["content"],
                            [s["tool"] for s in (meta or {}).get("steps", [])], ctx.llm_settings().model,
                            u["profile"].get("persona"))
            st.rerun()


# =====================================================================================================  help
def page_help():
    u = user()
    st.title("Help guide")
    st.caption("Ask how to do something in this app. For timetable questions use the Assistant.")
    st.session_state.setdefault("help", [])
    h = st.session_state.help
    left, right = st.columns([1.4, 1])
    with left:
        if not h:
            st.info("Hi! I can explain any part of the app. Try: *How do I change how the assistant talks to me?*")
        for m in h:
            with st.chat_message(m["role"], avatar="❓" if m["role"] == "assistant" else None):
                st.markdown(m["content"])
        q = st.chat_input("How do I…?")
        if q:
            with st.spinner("Looking it up…"):
                ans, mode = help_answer(ctx, h, q, u["username"])
            h += [{"role": "user", "content": q}, {"role": "assistant", "content": ans +
                                                    ("\n\n*(offline help)*" if mode == "offline" else "")}]
            st.rerun()
    with right, st.expander("Full guide", expanded=True):
        st.markdown(GUIDE)


# =====================================================================================================  profile
def page_profile():
    u = user()
    p = u["profile"]
    st.title("My profile")
    st.write(f"Signed in as **{u['display_name']}** (`{u['username']}`) · role: **{u['role']}**")
    with st.form("profile"):
        name = st.text_input("Display name", u["display_name"], max_chars=60)
        st.subheader("How the assistant talks to you")
        persona = st.radio("Style", list(PERSONAS), index=list(PERSONAS).index(p.get("persona", "friendly")),
                           format_func=lambda k: f"{PERSONAS[k]['label']}: {PERSONAS[k]['describe']}",
                           horizontal=False)
        st.subheader("Whose timetable is 'mine'")
        c1, c2 = st.columns(2)
        grp = c1.selectbox("Student group", ["(none)"] + ctx.ds.groups,
                           index=(ctx.ds.groups.index(p["group"]) + 1) if p.get("group") in ctx.ds.groups else 0)
        # A staff code gives access to staff features, so only an administrator can set it (Developer settings).
        c2.text_input("Staff code (set by the administrator)", p.get("staff_code") or "-", disabled=True)
        st.subheader("Display")
        costs = st.toggle("Show tokens and cost under each answer", show_costs(u))
        steps = st.toggle("Show 'How I found this' under answers", bool(p.get("show_tool_steps", True)))
        st.subheader("Assistant tools")
        st.caption("Switch off anything you don't want the assistant to use in your conversations.")
        env = ToolEnv(ctx, u, "profile", None)
        allowed = ctx.dev("allowed_tools")
        rows = [r for r in catalogue(discover(ctx.db), env) if r["tool"] != "-"
                and ((r["tool"] in allowed) if allowed is not None else r["origin"] == "built-in")
                and (r["roles"] == "everyone" or u["role"] in r["roles"] or u["role"] == "admin")]
        enabled = p.get("enabled_tools")
        picks = {}
        for r in rows:
            picks[r["tool"]] = st.toggle(f"**{r['label']}**: {r['description']}", key=f"tool-{r['tool']}",
                                         value=enabled is None or r["tool"] in enabled)
        if st.form_submit_button("Save", type="primary"):
            on = [t for t, v in picks.items() if v]
            auth.update_profile(u["username"], display_name=name, persona=persona,
                                group=None if grp == "(none)" else grp, show_costs=costs, show_tool_steps=steps,
                                enabled_tools=None if len(on) == len(picks) else on)
            st.success("Saved. Your next message uses the new settings.")
            st.rerun()

    st.subheader("What the assistant remembers about you")
    st.caption("It saves facts you tell it (e.g. 'I prefer mornings') so you don't have to repeat them.")
    mems = user_memories(runner.store, u["username"], 50)
    if not mems:
        st.write("Nothing yet.")
    for m in mems:
        c1, c2 = st.columns([6, 1])
        c1.write(f"• {m['text']}")
        if c2.button("Forget", key=f"forget-{m['key']}"):
            forget_user_memory(runner.store, u["username"], m["key"])
            st.rerun()

    with st.expander("Change password"):
        with st.form("pw"):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password (8+ characters)", type="password")
            if st.form_submit_button("Change"):
                try:
                    if not auth.login(u["username"], old):
                        raise ValueError("Current password is wrong.")
                    auth.set_password(u["username"], new)
                    st.success("Password changed.")
                except ValueError as e:
                    st.error(str(e))


# =====================================================================================================  usage
def usage_frame(username=None, days=30):
    rows = ctx.db.usage_rows(username, time.time() - days * 86400)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["ts"], unit="s").dt.date
    return df


def page_usage():
    u = user()
    st.title("My usage")
    st.caption("Every call to the AI model is counted. Costs are estimates from the provider's price list.")
    df = usage_frame(u["username"])
    if df.empty:
        st.info("No AI usage in the last 30 days.")
        return
    c = st.columns(4)
    c[0].metric("AI calls", len(df))
    c[1].metric("Input tokens", f"{df.input_tokens.sum():,}")
    c[2].metric("Output tokens", f"{df.output_tokens.sum():,}")
    c[3].metric("Estimated cost", money(df.cost_usd.sum()))
    st.bar_chart(df.groupby("date").cost_usd.sum(), y_label="USD per day")
    st.dataframe(df.groupby("purpose").agg(calls=("cost_usd", "size"), tokens_in=("input_tokens", "sum"),
                                           tokens_out=("output_tokens", "sum"), cost_usd=("cost_usd", "sum"))
                 .sort_values("cost_usd", ascending=False), use_container_width=True)


# =====================================================================================================  office tools
def page_tools():
    u = require_role("office")
    st.title("Timetable tools")
    t1, t2, t3 = st.tabs(["Re-solve and publish", "What-if", "Version history"])
    with t1:
        st.write("Runs the seven scheduling agents (audit → constraints → memory → CP-SAT solver → optimiser → "
                 "evaluation → audit) and writes an AI summary. **The result is a draft until you publish it.**")
        secs = st.slider("Solver time limit (seconds)", 10, 120, 30)
        if st.button("Run the scheduling agents", type="primary"):
            log = st.status("Agents working…", expanded=True)
            from timetabler.agents.pipeline import pipeline_checkpointer, run_pipeline
            try:
                llm = helper_llm(u["username"], "pipeline")
            except Exception:
                llm = None
            out = run_pipeline(ctx.ds, ctx.solver_mem, Scenario(name=f"re-solve by {u['username']}",
                                                                time_limit_s=secs),
                               ctx.prefs, on_step=lambda n, upd: log.write(f"✔ **{n}**"), llm_call=llm,
                               review=True, checkpointer=pipeline_checkpointer(REVIEW_DB))
            log.update(label="Agents finished", state="complete", expanded=False)
            if out.get("__interrupt__"):
                ctx.db.set_setting("pending_review", {"thread": out["thread_id"], **out["__interrupt__"][0]},
                                   u["username"])
            else:
                st.warning(f"No publishable timetable: {out.get('summary')}")
        rv = ctx.db.get_setting("pending_review")  # persisted: survives reloads and is shared by the Office
        if rv:
            with st.container(border=True):
                st.subheader(f"Draft {rv['run_id']} is waiting for your review")
                live = ctx.current_run()
                c = st.columns(3)
                c[0].metric("Quality score", f"{rv['score']:.1f}",
                            f"{rv['score'] - live['score']:+.1f} vs live" if live else None)
                c[1].metric("Hard-rule violations", len(rv.get("violations") or []))
                c[2].metric("Room utilisation", f"{rv.get('kpis', {}).get('room_utilisation', 0):.0%}"
                            if isinstance(rv.get("kpis", {}).get("room_utilisation"), (int, float)) else "-")
                if rv.get("explanation"):
                    st.caption("AI summary of the draft (the numbers above come from the solver):")
                    st.markdown(Guard(ctx.db).check_output(u["username"], rv["explanation"]).text)
                note = st.text_input("Note for the audit log")
                a, b = st.columns(2)
                for col, ok, label in ((a, True, "Publish"), (b, False, "Reject draft")):
                    if col.button(label, type="primary" if ok else "secondary", use_container_width=True):
                        from timetabler.agents.pipeline import pipeline_checkpointer, resume_pipeline
                        resume_pipeline(ctx.ds, ctx.solver_mem, rv["thread"], ok, note, u["username"], ctx.prefs,
                                        pipeline_checkpointer(REVIEW_DB))
                        ctx.db.set_setting("pending_review", None, u["username"])
                        st.success("Published. Everyone now sees the new timetable." if ok else "Draft rejected.")
                        st.rerun()
    with t2:
        st.write("Test a change without touching the live timetable.")
        c1, c2, c3 = st.columns(3)
        who = c1.selectbox("Staff member away", ["(nobody)"] + ctx.ds.staff)
        room = c2.selectbox("Room closed all week", ["(none)"] + [r.name for r in ctx.ds.rooms])
        day = c3.selectbox("Day (for the staff absence)", DAYS)
        if st.button("Run what-if"):
            sc = Scenario(name="what-if (tools page)")
            if who != "(nobody)":
                sc.staff_unavailable[who] = [[DAYS.index(day), h] for h in HOURS]
            if room != "(none)":
                sc.room_closed[room] = []
            with st.spinner("Re-solving a copy of the week…"):
                res = ctx.what_if(sc)
            st.json(res)
    with t3:
        runs = ctx.solver_mem.runs(30)
        st.dataframe(pd.DataFrame([{"id": r["id"], "when": pd.to_datetime(r["created"], unit="s"),
                                    "kind": r["scenario"].get("kind", "solve"), "name": r["scenario"].get("name"),
                                    "status": r["status"], "score": r["score"]} for r in runs]),
                     hide_index=True, use_container_width=True)


# =====================================================================================================  developer
def page_dev():
    u = require_role("admin")
    st.title("🛠 Developer settings")
    st.caption("Admin only. Changes apply to new conversations immediately. Every change is recorded with "
               "your username.")
    tabs = st.tabs(["Model", "System prompt", "Tools & plugins", "Security", "Knowledge (RAG)",
                    "Learning", "Usage & costs", "Observability", "Evaluation & critique"])
    with tabs[0]:
        dev_model(u)
    with tabs[1]:
        dev_prompt(u)
    with tabs[2]:
        dev_tools(u)
    with tabs[3]:
        dev_security(u)
    with tabs[4]:
        dev_rag(u)
    with tabs[5]:
        dev_learning(u)
    with tabs[6]:
        dev_usage()
    with tabs[7]:
        dev_observability(u)
    with tabs[8]:
        dev_eval(u)


def dev_model(u):
    cur = ctx.llm_settings()
    ids = list(MODELS)

    def fmt(m):
        ok, _ = available(m)
        i = MODELS[m]
        return f"{'🟢' if ok else '⚪'} {i['label']}  (${i['in']}/${i['out']} per M tokens)"
    model = st.selectbox("Model", ids, index=ids.index(cur.model) if cur.model in ids else 0, format_func=fmt)
    ok, why = available(model)
    (st.success if ok else st.warning)(why)
    params = model_info(model)["params"]
    st.caption("Only the settings this model accepts are shown. Claude 5 models don't take temperature/top-p; "
               "they use an effort level instead.")
    with st.form("gen"):
        c1, c2 = st.columns(2)
        v = {"model": model}
        v["max_tokens"] = c1.slider("Max output tokens", 256, 16000, int(cur.max_tokens), 256,
                                    help="Upper limit on the length of each answer.")
        v["timeout_s"] = c2.number_input("Timeout (s)", 10, 600, int(cur.timeout_s))
        if "temperature" in params:
            v["temperature"] = c1.slider("Temperature", 0.0, 2.0, float(cur.temperature), 0.05,
                                         help="Higher = more varied wording; lower = more deterministic.")
        if "top_p" in params:
            v["top_p"] = c2.slider("Top-p", 0.0, 1.0, float(cur.top_p), 0.05)
        if "frequency_penalty" in params:
            v["frequency_penalty"] = c1.slider("Frequency penalty", -2.0, 2.0, float(cur.frequency_penalty), 0.1)
        if "presence_penalty" in params:
            v["presence_penalty"] = c2.slider("Presence penalty", -2.0, 2.0, float(cur.presence_penalty), 0.1)
        if "seed" in params:
            s = c1.number_input("Seed (0 = none)", 0, 2 ** 31 - 1, int(cur.seed or 0))
            v["seed"] = int(s) or None
        if "effort" in params:
            v["effort"] = c1.select_slider("Effort", ["low", "medium", "high", "xhigh", "max"], cur.effort,
                                           help="How hard Claude thinks; higher costs more and takes longer.")
        if "reasoning_effort" in params:
            v["reasoning_effort"] = c2.select_slider("Reasoning effort", ["minimal", "low", "medium", "high"],
                                                     cur.reasoning_effort)
        rounds = st.slider("Max tool rounds per question", 1, 12, int(ctx.dev("max_tool_rounds") or 6))
        if st.form_submit_button("Save model settings", type="primary"):
            ctx.db.set_setting("llm", {**cur.to_dict(), **v}, u["username"])
            ctx.db.set_setting("max_tool_rounds", rounds, u["username"])
            st.success("Saved. New conversations use these settings.")
    if st.button("Test this model"):
        with st.spinner("Calling the model…"):
            try:
                m = ctx.chat_model()
                r = m.invoke("Reply with exactly: ready")
                ctx.tracker(u["username"], "dev-test")(r, "dev_test")
                st.success(f"{ctx.llm_settings().model}: {r.content if isinstance(r.content, str) else r.text}")
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}"[:400])


def dev_prompt(u):
    st.write("The assistant's prompt has three parts: the **core rules** (fixed in code, shown below, so they "
             "cannot be removed by editing), **your text** (identity, scope, tone), and a per-turn block added "
             "automatically (date, dataset facts, tools, persona, role, profile, memories, approved lessons).")
    with st.expander("Core rules (read-only)"):
        st.code(CORE_RULES, language=None)
    cur = ctx.dev("system_prompt")
    txt = st.text_area("System prompt", cur, height=380)
    c1, c2 = st.columns(2)
    if c1.button("Save prompt", type="primary"):
        ctx.db.set_setting("system_prompt", txt, u["username"])
        st.success("Saved.")
    if c2.button("Restore default"):
        ctx.db.set_setting("system_prompt", DEFAULT_SYSTEM_PROMPT, u["username"])
        st.rerun()
    st.subheader("Personas")
    st.json({k: v["style"] for k, v in PERSONAS.items()}, expanded=False)


def dev_tools(u):
    plugins = discover(ctx.db)
    env = ToolEnv(ctx, u, "dev", None)
    rows = catalogue(plugins, env)
    allowed = ctx.dev("allowed_tools")
    st.write(f"**{len(plugins)} plugins, {sum(r['tool'] != '-' for r in rows)} tools installed.** "
             "Allowed tools are offered to users (who can still switch them off for themselves).")
    with st.form("allowed"):
        picks = {}
        for r in rows:
            if r["tool"] == "-":
                st.error(f"{r['plugin']}: {r['description']}")
                continue
            c1, c2 = st.columns([1, 4])
            picks[r["tool"]] = c1.toggle(r["tool"], value=(r["tool"] in allowed) if allowed is not None
                                         else r["origin"] == "built-in",
                                         key=f"allow-{r['tool']}")
            c2.caption(f"{r['label']} · {r['description']} · roles: {r['roles']} · from {r['origin']}"
                       + (" · calls external API" if r["external"] else "")
                       + (" · needs human approval" if r["needs_approval"] else ""))
        if st.form_submit_button("Save allowed tools", type="primary"):
            on = [t for t, v in picks.items() if v]
            ctx.db.set_setting("allowed_tools", on, u["username"])  # explicit list: new tools start disabled
            st.success("Saved.")
    st.subheader("Add a plugin")
    st.markdown("**Option 1: drop-in Python file.** Put a file defining `PLUGIN = {...}` and `make_tools(env)` in "
                "`plugins/` (see `plugins/room_finder.py`), then it is picked up on the next question.")
    st.markdown("**Option 2: declarative HTTP tool** (no code). Calls a JSON API on an allow-listed host.")
    specs = ctx.db.get_setting("http_plugins", []) or []
    allow = ctx.db.get_setting("http_allowlist", DEFAULT_HTTP_ALLOWLIST)
    with st.form("httpplug"):
        name = st.text_input("Tool name (snake_case)", "uk_postcode_lookup")
        desc = st.text_input("What it does (the model reads this)", "Look up a UK postcode: returns region, "
                                                                     "latitude and longitude.")
        url = st.text_input("URL template (https, use {param})", "https://api.postcodes.io/postcodes/{postcode}")
        params = st.text_input("Parameters as name: description; …", "postcode: a UK postcode such as AB10 7GJ")
        roles = st.multiselect("Who may use it", ["student", "staff", "office", "admin"], ["admin"],
                               help="New tools are admin-only and switched off until you allow them above.")
        if st.form_submit_button("Add HTTP tool"):
            from urllib.parse import urlparse
            host = urlparse(url).hostname
            import re
            if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name) or not url.startswith("https://"):
                st.error("Use a snake_case name and an https URL.")
            elif host not in allow:
                st.error(f"{host} is not on the allow-list below. Add it first.")
            else:
                ps = dict(p.split(":", 1) for p in params.split(";") if ":" in p)
                specs = [s for s in specs if s["name"] != name] + [
                    {"name": name, "description": desc, "url": url, "roles": roles or ["admin"],
                     "params": {k.strip(): v.strip() for k, v in ps.items()}}]
                ctx.db.set_setting("http_plugins", specs, u["username"])
                st.success(f"Added {name}. Switch it on in the list above to make it available.")
                st.rerun()
    for s in specs:
        c1, c2 = st.columns([5, 1])
        c1.write(f"`{s['name']}` → {s['url']}")
        if c2.button("Remove", key=f"rm-{s['name']}"):
            ctx.db.set_setting("http_plugins", [x for x in specs if x["name"] != s["name"]], u["username"])
            st.rerun()
    hosts = st.text_input("HTTP allow-list (comma separated hosts)", ", ".join(allow))
    if st.button("Save allow-list"):
        ctx.db.set_setting("http_allowlist", [h.strip() for h in hosts.split(",") if h.strip()], u["username"])
        st.success("Saved.")


def dev_security(u):
    st.markdown("""**Guards in place**
- Input: rate limit (12 messages/minute per user), 2,000-character limit, prompt-injection patterns,
  harmful-request patterns, API-key detection, PII redaction (emails, phones, student IDs) before the model sees it.
- Optional AI classifier: a cheap low-effort call that blocks off-topic or manipulative messages.
- Tools: role checks (Office-only changes), allow-listed hosts for HTTP tools, tool output treated as data,
  human approval before any timetable change.
- Output: secret and system-prompt leak detection.
- Accounts: PBKDF2-SHA256 (200,000 iterations), developer settings limited to the admin role.""")
    on = st.toggle("Use the AI classifier as well", value=bool(ctx.dev("guard_llm")))
    if on != bool(ctx.dev("guard_llm")):
        ctx.db.set_setting("guard_llm", on, u["username"])
        st.rerun()
    st.subheader("Recent guard events")
    ev = ctx.db.q("SELECT ts, username, stage, verdict, reason, excerpt FROM guard_events ORDER BY ts DESC LIMIT 100")
    if ev:
        df = pd.DataFrame(ev)
        df["ts"] = pd.to_datetime(df["ts"], unit="s")
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.write("None yet.")
    st.subheader("Users")
    users = auth.users()
    st.dataframe(pd.DataFrame(users), hide_index=True, use_container_width=True)
    with st.form("role"):
        c1, c2, c3 = st.columns(3)
        who = c1.selectbox("User", [x["username"] for x in users])
        role = c2.selectbox("Role", ["student", "staff", "office", "admin"])
        code = c3.selectbox("Staff code", ["(none)"] + ctx.ds.staff)
        if st.form_submit_button("Update user"):
            auth.set_role(who, role)
            auth.update_profile(who, staff_code=None if code == "(none)" else code)
            st.success(f"{who} is now {role}" + (f" with staff code {code}." if code != "(none)" else "."))
    with st.form("deluser"):
        c1, c2 = st.columns([3, 1])
        gone = c1.selectbox("Delete an account", [x["username"] for x in users if x["username"] != u["username"]])
        if c2.form_submit_button("Delete") and gone:
            ctx.db.x("DELETE FROM users WHERE username=?", (gone,))
            st.success(f"Deleted {gone}.")
            st.rerun()
    with st.form("newuser"):
        st.write("**Create an account** (staff and Office accounts are created here)")
        c1, c2, c3, c4 = st.columns(4)
        un = c1.text_input("Username")
        nm = c2.text_input("Name", max_chars=60)
        rl = c3.selectbox("Role ", ["staff", "office", "student", "admin"])
        cd = c4.selectbox("Staff code ", ["(none)"] + ctx.ds.staff)
        tmp = st.text_input("Temporary password (they must change it at first sign-in)", type="password")
        if st.form_submit_button("Create"):
            try:
                auth.create_user(un, tmp, nm, rl, {"staff_code": None if cd == "(none)" else cd,
                                                   "must_change_password": True})
                st.success(f"Created {un}.")
            except ValueError as e:
                st.error(str(e))


def dev_rag(u):
    rag = dict(ctx.dev("rag") or {})
    st.write("The assistant's `search_knowledge` tool runs an **agentic RAG** sub-graph: retrieve (FAISS vectors "
             "+ keyword, fused) → the model grades each passage → rewrites the query if nothing is relevant → "
             "retries. Sources: the timetabling policy, one document per module/group/staff/room/day from the "
             "live timetable, and enrichment data from external APIs.")
    with st.form("rag"):
        c1, c2, c3 = st.columns(3)
        k = c1.slider("Passages per search (k)", 2, 10, int(rag.get("k", 5)))
        rw = c2.slider("Max query rewrites", 0, 3, int(rag.get("max_rewrites", 1)))
        emb = c3.selectbox("Embeddings", ["lsa", "openai"], index=["lsa", "openai"].index(rag.get("embeddings", "lsa")),
                           help="lsa = local, free, no API; openai = text-embedding-3-small (needs OPENAI_API_KEY)")
        if st.form_submit_button("Save", type="primary"):
            ctx.db.set_setting("rag", {"k": k, "max_rewrites": rw, "embeddings": emb}, u["username"])
            st.success("Saved.")
    kb = ctx.knowledge_base()
    st.caption(f"{len(kb.docs)} documents indexed.")
    q = st.text_input("Try a search", "Who teaches CM2003 and when?")
    if q:
        for d in kb.search(q, int(rag.get("k", 5))):
            st.markdown(f"**[{d.metadata['id']}]** {d.page_content[:300]}")
    st.subheader("Enrichment agent (external data)")
    st.write("Fetches UK bank holidays (gov.uk) and the Aberdeen weather forecast (Open-Meteo), has the model "
             "summarise the timetable impact, and adds the result to the knowledge base.")
    ext = ctx.db.get_setting("external_docs", []) or []
    st.caption(f"{len(ext)} external documents in the knowledge base.")
    if st.button("Run enrichment now"):
        from timetabler.ai.enrichment import enrich
        with st.spinner("Fetching…"):
            try:
                llm = helper_llm(u["username"], "enrichment")
            except Exception:
                llm = None
            out = enrich(ctx, llm)
        for line in out.get("log", []):
            st.write("•", line)
    for d in ext:
        with st.expander(d["id"]):
            st.write(d["text"])


def dev_learning(u):
    st.write("Users rate answers 1-5. The **learning agent** (LangGraph: load → analyse → distill lessons → "
             "adapt → record) turns that feedback into lessons injected into every new conversation, retrieval "
             "settings changes, and tool-review flags.")
    fb = ctx.db.q("SELECT ts, username, rating, comment, question, model, persona, processed FROM feedback "
                  "ORDER BY ts DESC LIMIT 200")
    if fb:
        df = pd.DataFrame(fb)
        c = st.columns(3)
        c[0].metric("Ratings", len(df))
        c[1].metric("Average", f"{df.rating.mean():.2f}/5")
        c[2].metric("Waiting to learn from", int((df.processed == 0).sum()))
        df["ts"] = pd.to_datetime(df["ts"], unit="s")
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.write("No ratings yet.")
    if st.button("Run the learning agent", type="primary"):
        with st.spinner("Learning from feedback…"):
            try:
                llm = helper_llm(u["username"], "learning")
            except Exception:
                llm = None
            out = build_learning_graph(ctx, runner.store, llm).invoke({})
        st.json(out.get("changes") or "No new feedback to learn from.")
    pend = lessons(runner.store, "pending")
    st.subheader(f"Lessons waiting for your approval ({len(pend)})")
    st.caption("Lessons come from user comments, which anyone can write, so none reaches the assistant's prompt "
               "until you approve it.")
    for l in pend:
        c1, c2, c3 = st.columns([6, 1, 1])
        c1.write(f"• {l['text']}  _(evidence: {l.get('evidence')} low ratings)_")
        if c2.button("Approve", key=f"ap-{l['key']}"):
            approve_lesson(runner.store, l["key"])
            st.rerun()
        if c3.button("Reject", key=f"rj-{l['key']}"):
            delete_lesson(runner.store, l["key"])
            st.rerun()
    st.subheader("Lessons in use")
    for l in lessons(runner.store):
        c1, c2 = st.columns([6, 1])
        c1.write(f"• {l['text']}  _(evidence: {l.get('evidence')})_")
        if c2.button("Delete", key=f"dl-{l['key']}"):
            delete_lesson(runner.store, l["key"])
            st.rerun()
    st.subheader("Learning log")
    for e in reversed((ctx.db.get_setting("learning_log", []) or [])[-10:]):
        st.markdown(f"**{pd.to_datetime(e['ts'], unit='s'):%Y-%m-%d %H:%M}** · {e['feedback_items']} ratings")
        for c in e["changes"]:
            st.write(f"  - {c['type']}: {c['detail']}")


def dev_usage():
    days = st.select_slider("Period", [1, 7, 30, 90], 30, format_func=lambda d: f"last {d} days")
    df = usage_frame(None, days)
    if df.empty:
        st.info("No usage.")
        return
    c = st.columns(4)
    c[0].metric("Calls", len(df))
    c[1].metric("Input tokens", f"{df.input_tokens.sum():,}")
    c[2].metric("Output tokens", f"{df.output_tokens.sum():,}")
    c[3].metric("Cost", money(df.cost_usd.sum()))
    st.bar_chart(df.pivot_table(index="date", columns="model", values="cost_usd", aggfunc="sum").fillna(0))
    for by in ("username", "model", "purpose"):
        st.write(f"**By {by}**")
        st.dataframe(df.groupby(by).agg(calls=("cost_usd", "size"), input_tokens=("input_tokens", "sum"),
                                        output_tokens=("output_tokens", "sum"), cost_usd=("cost_usd", "sum"))
                     .sort_values("cost_usd", ascending=False), use_container_width=True)


def dev_observability(u):
    import os
    ls = dict(ctx.dev("langsmith") or {})
    st.subheader("LangSmith tracing")
    has_key = bool(os.environ.get("LANGSMITH_API_KEY"))
    st.write(("🟢 LANGSMITH_API_KEY is set." if has_key else
              "⚪ Set LANGSMITH_API_KEY in secrets to send traces to LangSmith.") +
             " Every LangGraph node, LLM call and tool call is then traced with inputs, outputs, latency and cost.")
    with st.form("ls"):
        on = st.toggle("Send traces to LangSmith", bool(ls.get("enabled")))
        proj = st.text_input("Project", ls.get("project", "rgu-timetable"))
        if st.form_submit_button("Save"):
            ctx.db.set_setting("langsmith", {"enabled": on, "project": proj}, u["username"])
            st.success("Saved.")
    st.subheader("Built-in traces")
    st.caption("Every node of the assistant graph is timed and stored locally even without LangSmith.")
    tr = ctx.db.q("SELECT ts, username, thread_id, run_id, node, ms, detail FROM traces ORDER BY id DESC LIMIT 400")
    if tr:
        df = pd.DataFrame(tr)
        st.bar_chart(df.groupby("node").ms.mean(), y_label="average ms")
        runs = list(dict.fromkeys(df.run_id))[:30]
        pick = st.selectbox("Inspect a run", runs)
        sub = df[df.run_id == pick].iloc[::-1]
        for _, r in sub.iterrows():
            with st.expander(f"{r['node']} · {r['ms']:.0f} ms"):
                st.code(r["detail"] or "", language="json")
    st.subheader("Graphs")
    which = st.radio("Show", ["Assistant", "Scheduling agents", "Agentic RAG", "Learning agent", "Enrichment"],
                     horizontal=True)
    try:
        if which == "Assistant":
            g = runner._graph(u, "diagram", "concise")
        elif which == "Scheduling agents":
            from timetabler.agents.pipeline import Agents, build_graph
            g = build_graph(Agents(ctx.ds, ctx.solver_mem, ctx.prefs)).compile()
        elif which == "Agentic RAG":
            from timetabler.ai.rag import build_rag_graph
            g = build_rag_graph(ctx.knowledge_base(), lambda p, x: "", with_answer=True)
        elif which == "Learning agent":
            g = build_learning_graph(ctx, runner.store)
        else:
            from timetabler.ai.enrichment import build_enrichment_graph
            g = build_enrichment_graph(ctx)
        st.graphviz_chart(graph_dot(g))
        st.caption("Dashed arrows are conditional edges (the graph decides at run time).")
        with st.expander("Mermaid source (paste into mermaid.live)"):
            st.code(g.get_graph().draw_mermaid(), language=None)
    except Exception as e:
        st.warning(f"Could not draw the graph: {e}")


def dev_eval(u):
    from timetabler.ai.evaluate_rag import OUT_MD, QUICK_MD, QUICK_N, run_evaluation
    st.subheader("Ragas evaluation")
    st.write("Runs a question set with known correct answers (worked out from the dataset and the policy) through "
             "the assistant **as it is configured now** (model, prompt, knowledge settings, tools), then a judge "
             "model scores every answer with Ragas: faithfulness, answer relevancy, context precision and recall, "
             "factual correctness. The security suite needs no model.")
    with st.form("eval"):
        c1, c2 = st.columns([3, 2])
        mode = c1.radio("Run", ["quick", "full"], horizontal=False, format_func=lambda m: {
            "quick": f"Quick: {QUICK_N} knowledge questions + security suite (about 1-2 minutes, about $0.20)",
            "full": "Full: 14 knowledge + 5 end-to-end assistant questions + security suite "
                    "(about 5 minutes, about $1)"}[m])
        judges = [m for m in MODELS if available(m)[0]] or list(MODELS)
        default_j = "claude-sonnet-5-5" if "claude-sonnet-5-5" in judges else judges[0]
        judge = c2.selectbox("Judge model", judges, judges.index(default_j), format_func=lambda m: model_info(m)["label"],
                             help="Scores the answers. Use a different model from the one answering, so a model "
                                  "doesn't mark its own work.")
        go = st.form_submit_button("Run evaluation now", type="primary")
    if judge == ctx.llm_settings().model:
        st.warning("The judge is the same model that answers; scores may be generous. Pick a different judge.")
    if go:
        t0 = time.time()
        res, err = None, None
        with st.status("Evaluating… keep this page open.", expanded=True) as box:
            try:
                res = run_evaluation(judge=judge, quick=(mode == "quick"), live_db=ctx.db, by=u["username"],
                                     progress=box.write)
            except Exception as e:
                err = e
                box.update(label="Evaluation failed (steps so far below)", state="error", expanded=True)
            else:
                box.update(label=f"Evaluation finished in {time.time() - t0:.0f} s", state="complete",
                           expanded=False)
        if err is not None:
            st.error(model_error_message(err, u["role"]))
        if res:
            st.session_state.eval_result = res
    res = st.session_state.get("eval_result")
    if res:
        a = res["rag"]
        st.write(f"**Latest run** ({'quick' if res['meta']['quick'] else 'full'}, judge "
                 f"{model_info(res['meta']['judge'])['label']}): knowledge search, {a.get('cases', 0)} questions")
        labels = [("faithfulness", "Faithfulness"), ("answer_relevancy", "Answer relevancy"),
                  ("context_precision", "Context precision"), ("context_recall", "Context recall"),
                  ("factual_correctness", "Factual correctness")]
        cols = st.columns(len(labels))
        for col, (k, lab) in zip(cols, labels):
            v = a.get(k)
            col.metric(lab, "n/a" if v is None else f"{v:.2f}")
        b = res["agent"]
        c = st.columns(3)
        if b:
            c[0].metric("Assistant faithfulness", "n/a" if b.get("faithfulness") is None else f"{b['faithfulness']:.2f}")
            c[1].metric("Assistant factual correctness",
                        "n/a" if b.get("factual_correctness") is None else f"{b['factual_correctness']:.2f}")
        c[2].metric("Security suite", f"{res['guard_ok']}/{res['guard_total']}")
        st.caption(f"Answering cost ${res['meta']['generator_cost_usd']:.4f} (also in Usage & costs, purpose "
                   "'eval'); the judge's calls cost roughly the same again and are not counted. "
                   "n/a means the judge could not score that metric (often a model error).")
    for path, title, open_ in ((OUT_MD, "Latest full evaluation report", res is None or not res["meta"]["quick"]),
                               (QUICK_MD, "Latest quick evaluation report", bool(res and res["meta"]["quick"]))):
        if path.exists():
            with st.expander(title, expanded=open_):
                st.markdown(path.read_text())
    st.subheader("LLM critique")
    st.write("Asks the configured model to critique this app's usability, security and prompt engineering.")
    if st.button("Run critique now"):
        from timetabler.ai.critique import run_critique
        with st.spinner("The model is reviewing the app…"):
            try:
                text = run_critique(ctx, u["username"], out_name="CRITIQUE_LATEST.md")
                st.markdown(text)
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}"[:400])
    for name, title in (("CRITIQUE.md", "First critique"), ("CRITIQUE_RESPONSE.md", "What we changed"),
                        ("CRITIQUE_ROUND2.md", "Critique after the fixes"), ("CRITIQUE_LATEST.md", "Latest run")):
        f = ROOT / "docs" / name
        if f.exists():
            with st.expander(title):
                st.markdown(f.read_text())


# =====================================================================================================  navigation
u = user()
if not u:
    st.navigation([st.Page(page_login, title="Sign in", icon="🔑")]).run()
    st.stop()
if u["profile"].get("must_change_password"):
    st.navigation([st.Page(page_change_password, title="New password", icon="🔑")]).run()
    st.stop()

with st.sidebar:
    st.write(f"👤 **{u['display_name']}** · {u['role']}")
    if u["role"] == "admin" and ctx.db.q("SELECT 1 FROM users WHERE username IN ('office','mz','student') LIMIT 1"):
        st.error("Demo accounts with public passwords exist. Delete them or change their passwords before "
                 "real use (Developer settings → Security).")
    if st.button("Sign out", use_container_width=True):
        st.session_state.clear()
        st.rerun()

pages = {"": [st.Page(page_timetable, title="My timetable", icon="📅", url_path="timetable", default=True),
              st.Page(page_assistant, title="Assistant", icon="💬", url_path="assistant"),
              st.Page(page_help, title="Help guide", icon="❓", url_path="help"),
              st.Page(page_profile, title="My profile", icon="👤", url_path="profile"),
              st.Page(page_usage, title="My usage", icon="📊", url_path="usage")]}
if u["role"] in ("office", "admin"):
    pages["Timetabling Office"] = [st.Page(page_tools, title="Timetable tools", icon="🧩", url_path="tools")]
if u["role"] == "admin":
    pages["Administration"] = [st.Page(page_dev, title="Developer settings", icon="🛠", url_path="developer")]
st.navigation(pages).run()
