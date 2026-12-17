"""Query pipeline as a LangGraph StateGraph.

    analyze ──route──┬──> hybrid (multi-query × {BM25, vector} → RRF) ──┐
                     ├──> graph  (entity match → N-hop expansion)      ─┼─> fuse_rerank ─> generate
                     └──> both (fan-out, branches run in parallel) ─────┘

Nodes push progress to the client through LangGraph's custom stream (get_stream_writer), which the
FastAPI layer relays as Server-Sent Events.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.embeddings import cross_encode
from app.llm import REFUSAL_TEXT, AnswerResult, get_llm
from app.retrieval import GraphResult, Hit, bm25_search, graph_search, rrf_fuse, vector_search


class QueryState(TypedDict, total=False):
    tenant_id: uuid.UUID
    question: str
    mode: str  # auto | vector | graph | both
    reranker: str
    route: str
    rewrites: list[str]
    entities: list[str]
    candidates: list[Hit]
    graph: GraphResult
    final: list[Hit]
    context: str
    answer: str
    refused: bool


def _emit(event: str, data: Any) -> None:
    get_stream_writer()({"event": event, "data": data})


async def analyze(state: QueryState) -> dict:
    a = await get_llm().analyze(state["tenant_id"], state["question"])
    route = state.get("mode") if state.get("mode") in ("vector", "graph", "both") else a.route
    if route == "graph" and not a.entities:
        route = "both"  # nothing to anchor a graph walk on; keep text retrieval in play
    _emit("route", {"route": route, "auto_route": a.route, "reason": a.reason, "rewrites": a.rewrites,
                    "entities": a.entities})
    return {"route": route, "rewrites": a.rewrites, "entities": a.entities}


def pick_branches(state: QueryState) -> list[str]:
    return {"vector": ["hybrid"], "graph": ["graph"]}.get(state["route"], ["hybrid", "graph"])


async def hybrid(state: QueryState) -> dict:
    s = get_settings()
    queries = [state["question"], *state.get("rewrites", [])]
    k = s.candidates_per_retriever
    tasks = [f(state["tenant_id"], q, k) for q in queries for f in (vector_search, bm25_search)]
    lists = await asyncio.gather(*tasks)
    fused = rrf_fuse(lists, k=s.rrf_k)[: s.candidates_per_retriever]
    return {"candidates": fused}


async def graph(state: QueryState) -> dict:
    s = get_settings()
    res = await graph_search(state["tenant_id"], state.get("entities", []), hops=s.graph_hops,
                             max_chunks=s.graph_max_chunks)
    _emit("graph", {"matched_entities": res.matched,
                    "facts": [f"{f['src']} -[{f['relation']}]-> {f['dst']}" for f in res.facts[:15]]})
    return {"graph": res}


async def fuse_rerank(state: QueryState) -> dict:
    s = get_settings()
    cands = state.get("candidates", [])
    g: GraphResult = state.get("graph") or GraphResult()
    reranker = state.get("reranker") or s.reranker
    if cands and reranker != "none":
        passages = [f"{h.label()}\n{h.content}" for h in cands]
        if reranker == "claude":
            scores = await get_llm().rerank(state["tenant_id"], state["question"], passages)
        else:
            scores = await cross_encode(state["question"], passages)
        for h, sc in zip(cands, scores):
            h.rerank = round(float(sc), 4)
        cands = sorted(cands, key=lambda h: h.rerank or 0.0, reverse=True)
    final = cands[: s.rerank_top_n]
    # Graph evidence gets reserved slots: bridge passages of a multi-hop chain are often not
    # similar to the question itself, so a reranker would drop exactly the chunks we need.
    seen = {h.id for h in final}
    for h in g.hits:
        if h.id not in seen:
            final.append(h)
            seen.add(h.id)
        else:
            next(x for x in final if x.id == h.id).via_graph = True

    index = {h.id: i for i, h in enumerate(final, start=1)}
    blocks = [f"[{i}] {h.label()}:\n{h.content}" for i, h in enumerate(final, start=1)]
    facts = [f"{f['src']} -[{f['relation']}]-> {f['dst']} (source [{index[f['chunk_id']]}])"
             for f in g.facts if f["chunk_id"] in index]
    context = "\n\n".join(blocks)
    if facts:
        context += "\n\nKNOWLEDGE GRAPH FACTS\n" + "\n".join(facts)
    _emit("sources", [
        {"n": i, "chunk_id": str(h.id), "document_id": str(h.document_id), "filename": h.filename,
         "section": h.section, "page": h.page, "content": h.content, "via_graph": h.via_graph,
         "rerank": h.rerank, "rrf": round(h.rrf, 5) if h.rrf else None, "scores": h.scores}
        for i, h in enumerate(final, start=1)])
    return {"final": final, "context": context}


async def generate(state: QueryState) -> dict:
    final = state.get("final", [])
    if not final:  # nothing retrieved: refuse without spending a generation call
        _emit("token", {"text": REFUSAL_TEXT})
        _emit("done", {"refused": True, "cited": [], "usage": {}, "stop_reason": "no_context"})
        return {"answer": REFUSAL_TEXT, "refused": True}
    result = AnswerResult()
    async for text in get_llm().stream_answer(state["tenant_id"], state["question"], state["context"], result):
        _emit("token", {"text": text})
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", result.text) if 1 <= int(n) <= len(final)})
    refused = result.stop_reason == "refusal" or result.text.strip().startswith(REFUSAL_TEXT[:40])
    _emit("done", {"refused": refused, "cited": cited, "usage": result.usage, "stop_reason": result.stop_reason})
    return {"answer": result.text, "refused": refused}


def build_graph():
    g = StateGraph(QueryState)
    g.add_node("analyze", analyze)
    g.add_node("hybrid", hybrid)
    g.add_node("graph", graph)
    g.add_node("fuse_rerank", fuse_rerank)
    g.add_node("generate", generate)
    g.add_edge(START, "analyze")
    g.add_conditional_edges("analyze", pick_branches, ["hybrid", "graph"])
    g.add_edge("hybrid", "fuse_rerank")
    g.add_edge("graph", "fuse_rerank")
    g.add_edge("fuse_rerank", "generate")
    g.add_edge("generate", END)
    return g.compile()


query_graph = build_graph()


async def retrieve_only(tenant_id, question: str, mode: str = "auto", reranker: str | None = None) -> QueryState:
    """Run analyze → retrieve → fuse_rerank without generation (used by the offline eval)."""
    g = StateGraph(QueryState)
    for name, fn in (("analyze", analyze), ("hybrid", hybrid), ("graph", graph), ("fuse_rerank", fuse_rerank)):
        g.add_node(name, fn)
    g.add_edge(START, "analyze")
    g.add_conditional_edges("analyze", pick_branches, ["hybrid", "graph"])
    g.add_edge("hybrid", "fuse_rerank")
    g.add_edge("graph", "fuse_rerank")
    g.add_edge("fuse_rerank", END)
    return await g.compile().ainvoke({"tenant_id": tenant_id, "question": question, "mode": mode,
                                      "reranker": reranker or get_settings().reranker})
