# RGU Timetable Assistant: Architecture

## 1. Overview

```
                    ┌──────────────────────── Streamlit UI (streamlit_app.py) ───────────────────────┐
 sign-in (Auth) ──▶ │ My timetable · Assistant · Help guide · My profile · My usage                  │
                    │ Timetable tools (Office)          Developer settings (admin only)              │
                    └───────┬──────────────────────────────┬─────────────────────────────┬───────────┘
                            │ ask / resume(approve)        │ re-solve / publish          │ settings, runs
                            ▼                              ▼                             ▼
          ┌──── Assistant graph (LangGraph) ────┐  ┌─ Scheduling graph ─┐   ┌ Learning agent ┐ ┌ Enrichment ┐
          │ guard_in → prepare → agent ⇄ tools │  │ 7 agents + CP-SAT  │   │ feedback →     │ │ gov.uk +   │
          │          → guard_out → remember     │  │ → explain (LLM)    │   │ lessons, RAG   │ │ Open-Meteo │
          │ interrupt() inside propose_move     │  │ → human_review ⏸  │   │ tuning, flags  │ │ → KB       │
          └───────┬───────────────┬─────────────┘  └────────────────────┘   └────────────────┘ └────────────┘
                  │ tools (plugins)│ memory
                  ▼                ▼
   get_schedule, find_free_slots,   SqliteSaver (threads: short-term)
   get_kpis, search_knowledge ──▶   SqliteStore (user facts + global lessons: long-term)
     (agentic RAG sub-graph)        app.db (users, settings, usage, feedback, traces, guard events)
   run_what_if, propose_session_move ⏸, uk_bank_holidays, aberdeen_weather, find_empty_room, HTTP plugins
```

Every LLM call goes through one factory (`timetabler/ai/llm.py`) so the model, generation settings, token
accounting and cost apply everywhere: assistant, RAG grader, summaries, learning agent, help guide, evaluation.

## 2. The graphs

**Assistant** (`timetabler/ai/assistant_graph.py`).
- `guard_in` runs the input guards (section 5). A blocked message ends the turn with a polite refusal.
- `prepare` rebuilds the system prompt every turn, so profile changes apply at once. It joins the code-owned
  `CORE_RULES` (grounding, untrusted data, hard constraints, confidentiality), the admin's editable identity and
  scope text, today's date, dataset facts generated from the data, a workflow section built from the tools
  actually bound, an explicit order of precedence, the persona style, a role hint, the profile, the 12 most
  recent memories (labelled unverified) and the admin-approved lessons.
- `agent` is the tool-calling LLM, bounded by `max_tool_rounds`, making one tool call at a time. Tool results
  from earlier turns are shortened before they are resent. `tools` is a LangGraph `ToolNode`; tool errors go
  back to the model as text. A blocked message is replaced in the history, so it never reaches the model.
- `guard_out` checks the answer for secrets, system-prompt leaks, markdown images and untrusted links. If the
  tool-round limit is hit, it asks the model for a tool-less summary and removes the unanswered tool call.
- `remember` runs when the user states a lasting fact ("I prefer mornings"). It extracts the fact and stores it
  under `("users", <name>, "memories")`.
- The checkpointer is keyed by `thread_id`, so conversations survive reloads and can pause for approval.

**Human-in-the-loop change.** `propose_session_move` first validates the move against every hard constraint
(`evaluation.verify`). Only a valid move reaches `interrupt({"type": "approve_change", ...})`. The UI shows an
approval card. `Command(resume={"approved": ...})` continues the graph. On approval the change is committed as a
new timetable version with an audit record; on rejection nothing changes.

**Scheduling agents** (`timetabler/agents/pipeline.py`):
coordinator → audit_data → constraint_analysis → learning_recall → scheduling (CP-SAT feasibility) → optimization
(weighted soft constraints, retries) → evaluation → audit_decisions → learning_record → explain (LLM summary) →
human_review (`interrupt`, review mode) → report. In review mode the run is saved as a *draft*. It becomes the
live timetable only when the Office presses Publish.

**Agentic RAG** (`timetabler/ai/rag.py`), used through the `search_knowledge` tool:
retrieve (FAISS over local LSA embeddings + keyword ranker with exact-identifier pinning, fused by reciprocal rank)
→ grade (the LLM picks the relevant passages) → if none are relevant, rewrite the query and retry (bounded) →
generate with `[source-id]` citations. The corpus has the policy document, one document per module, group,
staff member, room and day, built from the live timetable, plus external documents from the enrichment agent.

**Feedback-learning agent** (`timetabler/ai/feedback.py`):
load unprocessed ratings → analyse (averages by persona/model, complaint themes, tools in low-rated answers) →
distill_lessons (the LLM proposes rules from low-rated answers. Comments are delimited and untrusted, and each
rule must cite at least 2 supporting examples) → adapt (store the rules as *pending*; when at least 2 users
complain about accuracy or missing answers, raise retrieval k and rewrites within bounds; flag tools for
review) → record (learning log, mark processed). A lesson reaches the prompt only after an admin approves it in
the Learning tab, so one user cannot plant instructions for everyone.

**Enrichment agent** (`timetabler/ai/enrichment.py`): fetch bank holidays (gov.uk) → fetch the Aberdeen
forecast (Open-Meteo) → summarise the timetable impact (LLM) → index into the knowledge base.

## 3. Models and settings
`MODELS` lists provider, price and *which settings each model accepts*. Claude 5 models take `max_tokens` and
`effort`, not temperature or top-p. OpenAI chat models take temperature, top-p, penalties and seed; reasoning
models take reasoning effort. Gemini and Ollama take temperature and top-p. The UI shows only the controls that
apply to the selected model. Helper calls (grading, summaries, memory extraction) use the same model at low
effort and a small token budget to keep costs down.

## 4. Plugins and tools
A plugin is a module with `PLUGIN` metadata (name, label, roles, external, hitl) and `make_tools(env)`. There are
three sources: built-ins (`timetabler/plugins/`), drop-in files (`plugins/*.py`) and declarative HTTP tools
stored in settings. HTTP tools only call hosts on the admin's allow-list, with a cache. The tools a user gets are
the installed tools, filtered by the role check, then the admin allow-list, then the user's own toggles.

## 5. Security
- Input guards:
  - rate limit of 12 messages per minute per user, shared across requests
  - 2,000-character limit
  - prompt-injection patterns
  - harmful-request patterns
  - API-key detection
  - PII redaction before the model sees the text
  - an optional LLM classifier
- Output guards: secret redaction and system-prompt leak detection.
- Prompt design: tool results and retrieved text are treated as data, not instructions. The rules are never
  revealed. The assistant never invents placements, and it states the source of each fact.
- Actions:
  - Role checks: only the Office and admins can propose changes. Custom and HTTP plugins are admin-only and
    off until allowed.
  - A human approval step before any write, enforced in `commit_assignments`, which needs the approval
    decision.
  - On resume, the tool checks that what the human approved still matches what would be committed.
  - Validation against every hard constraint, and an audit log entry for each change.
  - HTTP tools refuse redirects.
- Accounts:
  - PBKDF2-SHA256 with 200,000 iterations, a per-user salt and constant-time comparison.
  - Login failures are stored in the database, with a delay that grows per username and a global limit
    against password spraying.
  - No default admin password: it comes from an env var, or is random and must be changed at first sign-in.
  - Demo accounts exist only with `TT_DEMO=1`.
  - Self-registration is student-only; staff codes are set by the admin.
  - The developer area is restricted to the admin role.
- Secrets come only from environment variables or Streamlit secrets and are never displayed.

## 6. Observability
LangSmith tracing can be switched on in Developer settings (needs `LANGSMITH_API_KEY`). Without it, every node of
the assistant graph writes a local trace with its duration and an output summary. The Observability tab shows
average latency per node, a trace inspector per run, and diagrams of all five graphs. The `usage` table holds
every LLM call's tokens and cost.

## 7. Scheduling model (optimisation)

### 7.1 Problem model (Built)
* Time grid: 5 days × 8 hourly slots. A session of *d* hours may start at a published slot ending by 17:00.
  The 4h CM4017 lab has no published slot, so any start that finishes by 17:00 is allowed.
* Decision variable `x[s, roomOption, day, start] ∈ {0,1}`; about 10k booleans for this dataset.
* A *room option* is one room with enough seats. Only when no single room fits does it become a combination
  of up to 3 rooms; CM2003 (167 students) gets N533 + N528.

### 7.2 Hard constraints (Built, always enforced)
| Requirement | Implementation |
|---|---|
| Every session scheduled once | `AddExactlyOne` per session |
| Classroom availability / no room double-booking | `AddAtMostOne` per (room, day, hour) |
| Lecturer availability / no staff clash (all co-teaching staff attend) | `AddAtMostOne` per (staff, day, hour) + unavailability filters |
| Student group clash | `AddAtMostOne` per (group, day, hour); shared sessions block every listed group |
| Room capacity | only options whose seats ≥ cohort are generated |
| Room suitability | `Room.kinds`, set from optional `data/room_types.json`. The dataset has no room types, so by default all rooms take all types (flagged by the audit agent) |
| Duration / teaching-day window | start set limited to slots ending by 17:00 |
| Pinned sessions, closures (what-if) | variables filtered by `Scenario` |

### 7.3 Soft constraints (Built, weighted objective, weights in `solver.DEFAULT_WEIGHTS`)
student gaps (compactness), lunch hour, Wednesday afternoon, late finish / early start, staff daily load > 4h,
group daily load > 6h, teaching continuity (lecture before its practicals), same module twice in a day,
room fit (wasted seats), combined-room bookings, staff "avoid" preferences (`data/preferences.json`, empty
because the dataset has none).

### 7.4 Optimisation requirements
* Multi-objective by weighted sum with explicit, user-visible weights (Built). The optimality gap is reported
  for every run (Built).
* Two-phase solve: a feasibility-only solve seeds the weighted solve through solution hints (Built).
* Explainability: per-session rationale and full agent audit trail (Built).
* Lexicographic or Pareto mode (hard → students → staff → rooms) (Planned).


## 8. Data stores
| Store | Contents |
|---|---|
| `data/app.db` | users, settings (JSON, with who changed them), usage, feedback, traces, guard_events |
| `data/langgraph.db` | conversation checkpoints, user memories, global lessons |
| `data/memory.db` | timetable versions (solve / draft / rejected / what_if), audit log, learned solver weights |
| `data/pipeline_review.db` | paused scheduling runs waiting for publish |

For production, use Postgres: `PostgresSaver` / `PostgresStore` for LangGraph, and a Postgres connection for
the app tables.

## 9. Evaluation
`python -m timetabler.ai.evaluate_rag` runs three suites. (A) The agentic RAG answers 14 ground-truth questions
and Ragas scores faithfulness, answer relevancy, context precision, context recall and factual correctness.
(B) The full agent answers 5 questions, with its tool outputs as context. (C) The security guard runs 12
red-team and normal prompts. The ground truth is generated from the data. The judge is a different model from
the generator. Results: [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

## 10. Project structure
```
streamlit_app.py            UI (pages, approval cards, ratings, developer settings)
ui/common.py                cached context, grid rendering, graph diagrams
timetabler/ai/              llm, prompts, guard, auth, db, context, memory, rag, assistant_graph,
                            feedback, enrichment, help, evaluate_rag, critique
timetabler/plugins/         built-in tool plugins
plugins/                    drop-in plugins (room_finder.py example)
timetabler/agents/pipeline.py  scheduling agents on LangGraph
timetabler/{model,ingest,solver,evaluation,memory,knowledge}.py  domain + CP-SAT
tests/                      41 tests (no API key needed; the assistant graph is tested with a scripted model)
```

## 11. Findings from the dataset worth acting on
1. **CM2003 (167 students) does not fit any room.** It needs a relay across N533 and N528, or the cohort
   split into two lecture streams.
2. **N533 is booked 40 of 40 hours** in the solved week. It is the single point of failure: with N533 closed,
   no combination of up to three rooms seats CM2003, and the scenario is infeasible.
3. **Slot table typo:** the 1h slot "10:00–12:00" was read as 10:00–11:00.
4. **CM4017 is a 4h lab** with no 4h column in the slot table.
5. **CM3019 has two identical Lab rows.** They are treated as two streams; confirm with the module leader.
6. Busiest staff by contact hours: AF 21h, MZ 17h, then JL, YJ and SS at 15h each. Their days account for
   most of the remaining soft-constraint cost.

