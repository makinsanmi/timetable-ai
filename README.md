# RGU Timetable Assistant: an agentic timetabling system (LangGraph)

An agentic AI system that builds, explains and answers questions about the RGU School of Computing teaching
timetable (77 sessions, 26 student groups, 25 staff, 7 rooms).

| Requirement | Where it is |
|---|---|
| LangGraph orchestration | 5 graphs: assistant (`timetabler/ai/assistant_graph.py`), 7 scheduling agents (`timetabler/agents/pipeline.py`), agentic RAG (`timetabler/ai/rag.py`), feedback-learning agent (`timetabler/ai/feedback.py`), enrichment agent (`timetabler/ai/enrichment.py`) |
| LLM reasoning | Tool-calling agent; LLM grading/rewriting in RAG; LLM summary of every new timetable; LLM lesson distillation |
| Optimisation | OR-Tools CP-SAT with hard and weighted soft constraints (`timetabler/solver.py`) |
| RAG / agentic RAG | FAISS + keyword hybrid retrieval; retrieve → grade → rewrite → generate loop |
| Long-term memory | LangGraph `SqliteStore`: per-user facts and global lessons from feedback; solver history in `data/memory.db` |
| Short-term memory | LangGraph `SqliteSaver` checkpointer per conversation thread |
| Human-in-the-loop | `interrupt()` before any timetable change (approval card) and before publishing a re-solved timetable |
| Personality | Formal / Friendly / Concise personas (My profile) |
| Choice of LLM, multi-model | Claude Opus/Sonnet/Haiku 5.5, GPT-4.1 mini, GPT-4o mini, GPT-5 mini, Gemini 2.5 Flash/Pro, local Llama 3.1 (Ollama) |
| Generation settings | Max tokens, temperature, top-p, frequency/presence penalty, seed, effort, reasoning effort (only the ones the chosen model accepts) |
| Help | Help guide chatbot grounded in a written guide, with an offline FAQ fallback |
| Tokens and costs | Per answer, per user (My usage) and per user/model/purpose (admin dashboard) |
| External APIs | `uk_bank_holidays` (gov.uk), `aberdeen_weather` (Open-Meteo); enrichment agent adds both to the knowledge base |
| Auth and personalisation | Sign-in/registration, PBKDF2 passwords, roles, persona, group/staff code, per-user tool toggles, memories |
| Feedback loop | 1-5 star ratings + comment → learning agent → lessons in the system prompt, retrieval tuning, tool flags |
| 5+ tools, toggles, plugins | 9 tools in 6 plugins; admin allow-list, user toggles; drop-in Python plugins and no-code HTTP plugins |
| Security guards | Rate limit, length limit, prompt-injection and harmful-request filters, API-key detection, PII redaction, optional LLM classifier, output leak checks, role checks, host allow-list |
| Separate developer settings | Admin-only "Developer settings" page; users never see model or prompt settings |
| Observability | LangSmith (toggle) + built-in per-node traces and graph diagrams |
| Evaluation | Ragas report: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) |
| LLM critique | [docs/CRITIQUE.md](docs/CRITIQUE.md) and the fixes made: [docs/CRITIQUE_RESPONSE.md](docs/CRITIQUE_RESPONSE.md) |

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

```bash
pip install -r requirements.txt
```

Give it a model key (at least one). The simplest way is `.streamlit/secrets.toml`:

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
# OPENAI_API_KEY = "..."      # optional, for GPT models
# GOOGLE_API_KEY = "..."      # optional, for Gemini
# LANGSMITH_API_KEY = "..."   # optional, for LangSmith tracing
```

```bash
streamlit run streamlit_app.py
```

On first start an `admin` account is created. Its password is `TT_ADMIN_PASSWORD` if you set it. Otherwise a
random password is generated, printed in the terminal and saved to `data/initial_admin_password.txt`. You must
change it at first sign-in.

To try every role, start once with demo accounts (`student`, `mz` lecturer, `office`; password
`<username>-demo-2026`):

```bash
TT_DEMO=1 streamlit run streamlit_app.py
```

Demo accounts are only created when the database is new. Delete `data/app.db` to start again. Never use
`TT_DEMO=1` on a shared deployment: the admin page shows a warning while demo accounts exist.

Without a key, the timetable, profile and help pages still work; the assistant says it isn't configured.

## Other commands

```bash
pytest -q
```

```bash
python -m timetabler.ai.evaluate_rag
```

Add `--quick` for a 5-question check (writes `docs/EVALUATION_QUICK.md`, keeping the full report). Admins can also
run either from **Developer settings → Evaluation & critique → Run evaluation now**, with live progress.

```bash
python -m timetabler.ai.critique
```

```bash
python -m timetabler.cli solve --time 120
```

The FastAPI server (`uvicorn timetabler.api:app`) and `web/index.html` are the earlier, non-LangGraph version,
kept for reference.

## Add a plugin
Put a file in `plugins/` that defines `PLUGIN = {...}` and `make_tools(env)`; `plugins/room_finder.py` is an
example. Or add a no-code HTTP tool in Developer settings → Tools & plugins.

## Data files
`data/app.db` (users, settings, usage, feedback, traces), `data/langgraph.db` (conversations, memories, lessons),
`data/memory.db` (timetable versions and audit log). Delete them to start fresh. They are created on first run.
