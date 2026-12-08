"""Knowledge-enrichment agent (LangGraph): fetches external data sources and adds them to the RAG knowledge base.

  fetch_bank_holidays -> fetch_weather -> summarise (LLM, optional) -> index
Sources are recorded in `knowledge_sources` with fetch time and status, and the enriched documents are stored
in the app DB so every session's knowledge base includes them.
"""
from __future__ import annotations

import datetime as dt
import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from ..plugins.external_tools import bank_holidays, weather


class EnrichState(TypedDict, total=False):
    docs: list
    log: list


def build_enrichment_graph(ctx, llm_call=None):
    def fetch_bank_holidays(st: EnrichState):
        docs, log = list(st.get("docs", [])), list(st.get("log", []))
        try:
            today = dt.date.today()
            hol = [h for h in bank_holidays("scotland") if h["date"] >= today.replace(month=1, day=1).isoformat()]
            weekday = [h for h in hol if h["weekday"] not in ("Sat", "Sun")]
            text = ("Scottish bank holidays (source: gov.uk). Teaching on these dates may need to be rescheduled, "
                    "because the weekly timetable repeats every week of the semester.\n" +
                    "\n".join(f"- {h['date']} ({h['weekday']}): {h['title']}" for h in weekday))
            docs.append({"id": "external:bank-holidays-scotland", "source": "gov.uk", "text": text})
            ctx.db.x("INSERT OR REPLACE INTO knowledge_sources VALUES (?,?,?,?,?)",
                     ("gov.uk bank holidays (Scotland)", time.time(), 1, 1, f"{len(weekday)} weekday holidays"))
            log.append(f"bank holidays: {len(weekday)} weekday dates")
        except Exception as e:
            ctx.db.x("INSERT OR REPLACE INTO knowledge_sources VALUES (?,?,?,?,?)",
                     ("gov.uk bank holidays (Scotland)", time.time(), 0, 0, str(e)[:200]))
            log.append(f"bank holidays failed: {e}")
        return {"docs": docs, "log": log}

    def fetch_weather(st: EnrichState):
        docs, log = list(st.get("docs", [])), list(st.get("log", []))
        try:
            w = weather(7)
            text = ("Aberdeen weather forecast for the coming week (source: Open-Meteo, fetched "
                    f"{dt.datetime.now():%Y-%m-%d %H:%M}).\n" +
                    "\n".join(f"- {d['weekday']} {d['date']}: {d['conditions']}, {d['min_c']}-{d['max_c']} °C, "
                              f"rain {d['rain_mm']} mm, wind up to {d['wind_kmh']} km/h" for d in w))
            docs.append({"id": "external:weather-aberdeen", "source": "open-meteo.com", "text": text})
            ctx.db.x("INSERT OR REPLACE INTO knowledge_sources VALUES (?,?,?,?,?)",
                     ("Open-Meteo Aberdeen forecast", time.time(), 1, 1, f"{len(w)} days"))
            log.append(f"weather: {len(w)} days")
        except Exception as e:
            ctx.db.x("INSERT OR REPLACE INTO knowledge_sources VALUES (?,?,?,?,?)",
                     ("Open-Meteo Aberdeen forecast", time.time(), 0, 0, str(e)[:200]))
            log.append(f"weather failed: {e}")
        return {"docs": docs, "log": log}

    def summarise(st: EnrichState):
        """LLM reasoning step: relate the external data to the timetable (only when a model is configured)."""
        if not llm_call or not st.get("docs"):
            return {}
        joined = "\n\n".join(d["text"] for d in st["docs"])
        note = llm_call("In at most 5 bullet points, say what the following external information means for a "
                        "university teaching timetable that runs Monday-Friday 09:00-17:00 every week. Mention "
                        "specific dates and weekdays.\n\n" + joined, "enrichment_summary")
        docs = st["docs"] + [{"id": "external:impact-summary", "source": "enrichment agent (LLM)",
                              "text": "Impact of external events on the timetable:\n" + note}]
        return {"docs": docs, "log": st["log"] + ["impact summary written"]}

    def index(st: EnrichState):
        ctx.db.set_setting("external_docs", st.get("docs", []), "enrichment-agent")
        ctx.db.set_setting("enrichment_last_run", {"ts": time.time(), "log": st.get("log", [])}, "enrichment-agent")
        return {}

    g = StateGraph(EnrichState)
    for name, fn in [("fetch_bank_holidays", fetch_bank_holidays), ("fetch_weather", fetch_weather),
                     ("summarise", summarise), ("index", index)]:
        g.add_node(name, fn)
    g.set_entry_point("fetch_bank_holidays")
    g.add_edge("fetch_bank_holidays", "fetch_weather")
    g.add_edge("fetch_weather", "summarise")
    g.add_edge("summarise", "index")
    g.add_edge("index", END)
    return g.compile()


def enrich(ctx, llm_call=None) -> dict:
    return build_enrichment_graph(ctx, llm_call).invoke({"docs": [], "log": []})
