"""Built-in plugin: agentic RAG search over policy, timetable facts and enriched external knowledge."""
from __future__ import annotations

from langchain_core.tools import tool

from ..ai.rag import build_rag_graph

PLUGIN = {"name": "knowledge", "label": "Knowledge search (RAG)",
          "description": "Searches timetabling policy, per-module/staff/group/room facts and external data; "
                         "an LLM grades the passages and rewrites the query when nothing relevant is found.",
          "roles": None, "external": False, "hitl": False, "tools": ["search_knowledge"]}


def make_tools(env):
    ctx = env.ctx

    @tool
    def search_knowledge(query: str) -> str:
        """Search the knowledge base (timetabling policy, rules, facts about modules, staff, student groups,
        rooms and days, bank holidays and weather). Returns relevant passages with source ids to cite."""
        cfg = ctx.dev("rag") or {}
        graph = build_rag_graph(ctx.knowledge_base(), env.llm_call, k=int(cfg.get("k", 5)),
                                max_rewrites=int(cfg.get("max_rewrites", 1)), with_answer=False)
        st = graph.invoke({"question": query, "trail": []})
        docs = st.get("relevant") or []
        if not docs:
            return f"No relevant passages found (search steps: {' | '.join(st.get('trail', []))})."
        return "\n\n".join(f"[{d.metadata['id']}] (source: {d.metadata['source']})\n{d.page_content}" for d in docs)

    return [search_knowledge]
