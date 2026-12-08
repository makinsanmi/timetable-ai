"""Agentic RAG.

Knowledge base
  * Sources: policy documents (knowledge/*.md), one generated document per module / staff member / student group /
    room describing the *current* timetable, and external documents added by the enrichment agent (UK bank
    holidays, Aberdeen weather, admin-registered sources).
  * Hybrid retrieval: FAISS vector search over local LSA embeddings (TF-IDF + truncated SVD, so it works with no
    embedding API) fused with a keyword ranker that boosts exact identifiers (module codes, staff initials, rooms),
    using reciprocal-rank fusion. A provider embedding model can replace LSA (Developer settings).

Agentic loop (LangGraph subgraph)
  retrieve -> grade (LLM judges which passages are relevant) -> [enough? generate : rewrite query -> retrieve]
  The main assistant calls this through the `search_knowledge` tool, so the *agent* decides when to retrieve.
"""
from __future__ import annotations

import hashlib
import re
from typing import TypedDict

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

from ..knowledge import KNOWLEDGE_DIR, Retriever, build_index
from ..model import DAYS
from .llm import text_of
from .prompts import RAG_ANSWER_PROMPT, REWRITE_PROMPT


class LSAEmbeddings(Embeddings):
    """Local, deterministic embeddings: TF-IDF (word 1-2 grams + identifier tokens) reduced with truncated SVD."""

    def __init__(self, dims: int = 192):
        self.dims = dims
        self._vec = None
        self._svd = None

    def fit(self, texts: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
                                    lowercase=True, min_df=1)
        X = self._vec.fit_transform(texts)
        k = max(2, min(self.dims, X.shape[1] - 1, X.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        return self

    def _embed(self, texts):
        Z = self._svd.transform(self._vec.transform(texts))
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
        return Z.astype("float32").tolist()

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


def timetable_documents(ds, assignments) -> list[Document]:
    docs = []
    if KNOWLEDGE_DIR.exists():
        for p in sorted(KNOWLEDGE_DIR.glob("*.md")):
            for i, chunk in enumerate(re.split(r"\n(?=## )", p.read_text())):
                if chunk.strip():
                    docs.append(Document(chunk.strip(), metadata={"id": f"{p.stem}#{i}", "source": f"knowledge/{p.name}"}))
    idx = build_index(ds, assignments)
    for d in idx.docs:
        if d["source"] == "dataset":
            docs.append(Document(d["text"], metadata={"id": d["id"], "source": "timetable"}))
    # per-day overview documents help "what is on Tuesday" style questions
    where = {a.session_id: a for a in assignments}
    for di, day in enumerate(DAYS):
        rows = sorted((a for a in assignments if a.day == di), key=lambda a: a.start)
        lines = [f"Timetable for {day}: {len(rows)} sessions."]
        for a in rows:
            s = ds.session(a.session_id)
            lines.append(f"- {a.start:02d}:00-{a.end:02d}:00 {s.module} {s.kind} in {'+'.join(a.rooms)} "
                         f"({', '.join(s.groups)}; staff {', '.join(s.staff)})")
        docs.append(Document("\n".join(lines), metadata={"id": f"day:{day}", "source": "timetable"}))
    return docs


class KnowledgeBase:
    def __init__(self, embeddings: str = "lsa"):
        self.embeddings_kind = embeddings
        self.docs: list[Document] = []
        self.vs = None
        self.kw = Retriever()
        self.key = None

    def build(self, docs: list[Document]):
        from langchain_community.vectorstores import FAISS
        key = hashlib.sha1("".join(d.page_content for d in docs).encode()).hexdigest()
        if key == self.key:
            return self
        texts = [d.page_content for d in docs]
        if self.embeddings_kind == "openai":
            from langchain_openai import OpenAIEmbeddings
            emb = OpenAIEmbeddings(model="text-embedding-3-small")
        else:
            emb = LSAEmbeddings().fit(texts)
        self.vs = FAISS.from_documents(docs, emb)
        self.kw = Retriever()
        for d in docs:
            self.kw.add(d.metadata["id"], d.page_content, d.metadata["source"])
        self.docs, self.key = docs, key
        return self

    DAY_NAMES = {"monday": "Mon", "tuesday": "Tue", "wednesday": "Wed", "thursday": "Thu", "friday": "Fri"}

    def search(self, query: str, k: int = 5) -> list[Document]:
        """Hybrid search: exact entity documents first, then reciprocal-rank fusion of vector + keyword rankings."""
        for full, short in self.DAY_NAMES.items():
            query = re.sub(rf"\b{full}\b", f"{full} {short}", query, flags=re.I)
        by_id = {d.metadata["id"]: d for d in self.docs}
        pinned = [h["id"] for h in self.kw.search(query, k=k) if h["score"] >= 5][:3]
        scores: dict[str, float] = {}
        for rank, d in enumerate(self.vs.similarity_search(query, k=k * 3)):
            scores[d.metadata["id"]] = scores.get(d.metadata["id"], 0) + 1 / (60 + rank)
        for rank, h in enumerate(self.kw.search(query, k=k * 3)):
            scores[h["id"]] = scores.get(h["id"], 0) + 1.2 / (60 + rank)  # identifiers matter in this domain
        # Policy passages that name an identifier from the query (e.g. the "oversize cohorts" rule names CM2003)
        # explain *why*; entity documents alone only say *what*. Keep the best one in the results.
        ids = {t.upper() for t in re.findall(r"\b(?:[A-Z]{2,3}\d{3,4}|N\d{3})\b", query, re.I)}
        policy = [i for i in sorted(scores, key=lambda i: -scores[i]) if i in by_id
                  and by_id[i].metadata["source"] != "timetable"
                  and any(x in by_id[i].page_content.upper() for x in ids)][:1]
        top = pinned + policy + [i for i in sorted(scores, key=lambda i: -scores[i]) if i not in pinned + policy]
        top = top[:k]
        return [by_id[i] for i in top if i in by_id]


# ----------------------------------------------------------------------------- agentic RAG subgraph
class RAGState(TypedDict, total=False):
    question: str
    query: str
    docs: list
    relevant: list
    attempts: int
    answer: str
    trail: list


GRADE_PROMPT = """Which numbered passages contain information that helps answer the question about a university \
timetable? Reply with exactly one line in this format: "RELEVANT: 1,3" (passage numbers), or "RELEVANT: none".

Question: {question}

{passages}"""


def build_rag_graph(kb: KnowledgeBase, llm_call, k: int = 5, max_rewrites: int = 1, with_answer: bool = True):
    """llm_call(prompt:str, purpose:str) -> str  (wraps model, usage tracking and tracing)."""

    def retrieve(st: RAGState):
        q = st.get("query") or st["question"]
        docs = kb.search(q, k=k)
        return {"docs": docs, "trail": st.get("trail", []) + [f"retrieve: {q}"]}

    def grade(st: RAGState):
        docs = st["docs"]
        if not docs:
            return {"relevant": []}
        passages = "\n\n".join(f"[{i + 1}] ({d.metadata['id']}) {d.page_content[:900]}" for i, d in enumerate(docs))
        out = llm_call(GRADE_PROMPT.format(question=st["question"], passages=passages), "rag_grade")
        m = re.search(r"RELEVANT:\s*([0-9,\s]+|none)", out, re.I)   # parse only the answer line
        nums = {int(n) for n in re.findall(r"\d+", m.group(1))} if m else set()
        rel = [d for i, d in enumerate(docs) if i + 1 in nums]
        return {"relevant": rel, "trail": st["trail"] + [f"grade: {len(rel)}/{len(docs)} relevant"]}

    def rewrite(st: RAGState):
        q = llm_call(REWRITE_PROMPT.format(question=st["question"], previous=st.get("query") or st["question"]),
                     "rag_rewrite").strip().strip('"')
        return {"query": q, "attempts": st.get("attempts", 0) + 1, "trail": st["trail"] + [f"rewrite -> {q}"]}

    def generate(st: RAGState):
        ctx = st.get("relevant") or []
        context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in ctx) or "(no relevant context)"
        ans = llm_call(RAG_ANSWER_PROMPT.format(context=context, question=st["question"]), "rag_answer")
        return {"answer": ans}

    def route(st: RAGState):
        if st.get("relevant"):
            return "generate" if with_answer else END
        if st.get("attempts", 0) < max_rewrites:
            return "rewrite"
        return "generate" if with_answer else END

    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    if with_answer:
        g.add_node("generate", generate)
        g.add_edge("generate", END)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, (["generate"] if with_answer else [END]) + ["rewrite"])
    g.add_edge("rewrite", "retrieve")
    return g.compile()


def simple_llm_call(model, tracker=None):
    """Adapter: plain prompt -> text, recording usage through tracker(msg, purpose)."""
    def call(prompt: str, purpose: str) -> str:
        msg = model.invoke([HumanMessage(prompt)])
        if tracker:
            tracker(msg, purpose)
        return text_of(msg)
    return call
