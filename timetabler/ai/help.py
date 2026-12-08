"""Interactive help: an in-app guide chatbot (LLM, grounded in GUIDE) with an offline FAQ fallback."""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .llm import text_of
from .prompts import HELP_SYSTEM

GUIDE = """
## Signing in
Students can create their own account on the sign-in page ("Create an account"). Staff and Timetabling Office
accounts are created by the administrator, who gives you a temporary password that you change at first sign-in.
After 5 wrong passwords you have to wait a little before trying again. Your role decides what you can do:
students and staff can view and ask; staff can also run what-if checks; the Timetabling Office can propose
changes; admins see Developer settings.

## My timetable
Shows your week automatically (your student group or your staff code from My profile). Use the selector to
look at any group, staff member, room or the whole school. Blue = lecture, pale blue = lab, amber = tutorial.
Hatched column = lunch hour. A red dashed outline means the class uses two rooms together.

## Ask the assistant
Type a question such as "When am I free on Thursday?", "Which room is CM2003 in?", "Is there a bank holiday in
May?" or "What happens if MZ is away on Monday?". Below each answer you can open "How I found this" to see which
tools were used, and rate the answer with 1-5 stars and an optional comment. Ratings teach the assistant.
Start a new conversation with "New conversation". Your conversations are kept so you can come back to them.

## Approving changes (Timetabling Office)
When you ask the assistant to move a class, it first checks every hard rule (no clashes, room big enough). If the
move is valid it shows an approval card with the before/after and the quality score. Nothing changes until you
press Approve. The card shows who is affected and which quality measures change. Reject keeps the timetable as it
is. If you leave and come back, the card is still there; typing a new message instead cancels the proposal.

## What-if
Staff and the Office can test "what if" questions (someone away, a room closed). The system re-solves the week
in about 20 seconds and shows what would change. The live timetable is not changed.

## Re-solving the timetable (Office/admin)
"Timetable tools" -> "Re-solve" runs the seven scheduling agents. The new timetable is a draft with an AI
summary; it only goes live when you press Publish.

## My profile
Choose how the assistant talks to you: Formal, Friendly or Concise; it applies from your next message. Set your
student group so "my classes" works (staff codes are set by the administrator). Choose whether to show tokens and
cost under answers. Switch tools on or off for your own conversations. See and delete what the assistant
remembers about you.

## Usage and costs
Every AI call is counted. "My usage" shows tokens and the estimated cost of your conversations.

## Privacy and safety
Do not paste passwords, API keys or personal data. Email addresses, phone numbers and ID numbers are removed
before anything is sent to the AI model. Attempts to make the assistant ignore its rules are blocked and logged.

## Developer settings (admin only)
Model choice (Claude, GPT, Gemini, local Llama), temperature, max tokens and other generation settings, the
system prompt, which tools are installed and allowed, plugins, the AI security classifier, RAG settings,
LangSmith tracing, evaluation and the LLM critique.
"""

FAQ = [(r"\b(log ?in|sign ?in|password)\b", "Signing in"), (r"\b(my week|my timetable|colou?r|legend)\b", "My timetable"),
       (r"\b(ask|question|assistant|rate|stars?|feedback)\b", "Ask the assistant"),
       (r"\b(approve|approval|move|change)\b", "Approving changes (Timetabling Office)"),
       (r"\bwhat.?if\b|\baway\b|\bclosed?\b", "What-if"), (r"\b(re-?solve|publish|draft)\b", "Re-solving the timetable (Office/admin)"),
       (r"\b(profile|persona|formal|friendly|concise|tone|remember|memory|tools?)\b", "My profile"),
       (r"\b(cost|tokens?|usage)\b", "Usage and costs"), (r"\b(privacy|safe|personal|data|key)\b", "Privacy and safety"),
       (r"\b(model|temperature|settings|developer|plugin|prompt)\b", "Developer settings (admin only)")]


def section(title: str) -> str:
    m = re.search(rf"## {re.escape(title)}\n(.*?)(?=\n## |\Z)", GUIDE, re.S)
    return m.group(1).strip() if m else ""


def offline_answer(q: str) -> str:
    for rx, title in FAQ:
        if re.search(rx, q.lower()):
            return f"**{title}**\n\n{section(title)}"
    return "I can help with: " + ", ".join(t for _, t in FAQ) + ". Which one?"


def help_answer(ctx, history: list[dict], question: str, username: str) -> tuple[str, str]:
    """Returns (answer, mode). Uses the configured LLM at low effort; falls back to the FAQ offline."""
    try:
        model = ctx.chat_model({"effort": "low", "max_tokens": 800, "temperature": 0.2})
        msgs = [SystemMessage(HELP_SYSTEM.format(guide=GUIDE))]
        for m in history[-6:]:
            msgs.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
        msgs.append(HumanMessage(question))
        resp = model.invoke(msgs)
        ctx.tracker(username, "help")(resp, "help_guide")
        return text_of(resp), "ai"
    except Exception:
        return offline_answer(question), "offline"
