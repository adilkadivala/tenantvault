"""Offline eval: retrieval hit rate / MRR per retriever config, plus an optional faithfulness spot check.

Usage (DB from .env, demo tenant already ingested):
    uv run python -m scripts.eval                       # retrieval metrics only (Haiku for router/rewrites)
    LLM_MODE=fake uv run python -m scripts.eval         # no API calls at all
    uv run python -m scripts.eval --faithfulness 5      # + generate 5 answers, judge them with Haiku

Metrics
- hit@k: every evidence substring appears in the top-k retrieved chunks (strict for multi-hop).
- MRR: 1 / rank of the first chunk containing any evidence substring (0 if none in top-k).
- evidence recall: fraction of evidence substrings found in top-k (partial credit for multi-hop).
- faithfulness: share of answer sentences a Haiku judge marks as supported by the cited context;
  out-of-scope questions must be refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from pathlib import Path

from app import db
from app.config import get_settings
from app.retrieval import bm25_search, rrf_fuse, vector_search
from app.security import tenant_for_key

GOLDEN = Path(__file__).with_name("eval_golden.json")


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def score(chunks: list[str], evidence: list[str]) -> tuple[bool, float, float]:
    texts = [norm(c) for c in chunks]
    ev = [norm(e) for e in evidence]
    found = [any(e in t for t in texts) for e in ev]
    first = next((i for i, t in enumerate(texts, 1) if any(e in t for e in ev)), None)
    return all(found), (1 / first if first else 0.0), sum(found) / len(ev)


async def run_config(name: str, tid, q: str, k: int) -> list[str]:
    s = get_settings()
    if name == "bm25":
        return [h.content for h in await bm25_search(tid, q, k)]
    if name == "dense":
        return [h.content for h in await vector_search(tid, q, k)]
    if name == "hybrid_rrf":
        lists = await asyncio.gather(vector_search(tid, q, s.candidates_per_retriever),
                                     bm25_search(tid, q, s.candidates_per_retriever))
        return [h.content for h in rrf_fuse(list(lists), s.rrf_k)[:k]]
    from app.pipeline import retrieve_only

    if name == "hybrid_rerank":
        st = await retrieve_only(tid, q, mode="vector")
    else:  # full: LangGraph router + multi-query + graph
        st = await retrieve_only(tid, q, mode="auto")
    return [h.content for h in st["final"]]


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"sentences": {"type": "array", "items": {
        "type": "object",
        "properties": {"sentence": {"type": "string"}, "supported": {"type": "boolean"}},
        "required": ["sentence", "supported"], "additionalProperties": False}}},
    "required": ["sentences"], "additionalProperties": False,
}


async def faithfulness(tid, questions: list[str], out_of_scope: list[str]) -> dict:
    from app.llm import ClaudeLLM
    from app.pipeline import query_graph

    judge = ClaudeLLM()
    per_q, refusals = [], []
    for q in questions + out_of_scope:
        st = await query_graph.ainvoke({"tenant_id": tid, "question": q, "mode": "auto"})
        if q in out_of_scope:
            refusals.append({"q": q, "refused": st["refused"], "answer": st["answer"]})
            continue
        data = await judge._json(
            tid,
            "You check RAG answers for faithfulness. Split the ANSWER into sentences. For each, decide whether "
            "the CONTEXT fully supports it (supported=true) or not. Citations like [2] are not claims.",
            f"CONTEXT\n{st['context']}\n\nANSWER\n{st['answer']}", JUDGE_SCHEMA, 3000)
        sents = (data or {}).get("sentences", [])
        frac = sum(s["supported"] for s in sents) / len(sents) if sents else 0.0
        cited = bool(re.search(r"\[\d+\]", st["answer"]))
        per_q.append({"q": q, "faithfulness": round(frac, 3), "has_citations": cited, "refused": st["refused"],
                      "answer": st["answer"],
                      "unsupported": [s["sentence"] for s in sents if not s["supported"]]})
    return {
        "mean_faithfulness": round(statistics.mean(p["faithfulness"] for p in per_q), 3) if per_q else None,
        "citation_rate": round(statistics.mean(p["has_citations"] for p in per_q), 3) if per_q else None,
        "out_of_scope_refusal_rate": round(statistics.mean(r["refused"] for r in refusals), 3) if refusals else None,
        "answers": per_q, "refusals": refusals,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=None, help="tenant API key (default: DEMO_API_KEY)")
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--configs", default="bm25,dense,hybrid_rrf,hybrid_rerank,full")
    ap.add_argument("--faithfulness", type=int, default=0, help="number of questions to generate + judge")
    ap.add_argument("--out", default="eval_results.json")
    args = ap.parse_args()

    s = get_settings()
    s.rerank_top_n = args.k  # reranked configs return k chunks; `full` adds up to graph_max_chunks graph slots
    await db.open_pool(s)
    tenant = await tenant_for_key(args.api_key or s.demo_api_key)
    if tenant is None:
        raise SystemExit("tenant not found; start the app once so the demo tenant is seeded")
    golden = json.loads(GOLDEN.read_text())
    qs = golden["questions"]

    results: dict = {"k": args.k, "configs": {}}
    print(f"{'config':<15}{'type':<11}{'hit@k':>7}{'MRR':>7}{'ev.recall':>11}")
    for cfg in args.configs.split(","):
        rows = []
        for item in qs:
            chunks = await run_config(cfg, tenant.id, item["q"], args.k)
            hit, rr, rec = score(chunks, item["evidence"])
            rows.append({"q": item["q"], "type": item["type"], "hit": hit, "rr": rr, "recall": rec})
        results["configs"][cfg] = rows
        for t in ("single", "multi-hop", "all"):
            sub = [r for r in rows if t == "all" or r["type"] == t]
            print(f"{cfg:<15}{t:<11}{statistics.mean(r['hit'] for r in sub):>7.2f}"
                  f"{statistics.mean(r['rr'] for r in sub):>7.2f}{statistics.mean(r['recall'] for r in sub):>11.2f}")
    if args.faithfulness:
        f = await faithfulness(tenant.id, [q["q"] for q in qs][-args.faithfulness:], golden["out_of_scope"])
        results["faithfulness"] = f
        print(f"\nfaithfulness (mean, {len(f['answers'])} answers): {f['mean_faithfulness']}")
        print(f"citation rate: {f['citation_rate']}   out-of-scope refusal rate: {f['out_of_scope_refusal_rate']}")
        for a in f["answers"]:
            if a["unsupported"]:
                print(f"  unsupported in {a['q']!r}: {a['unsupported']}")
    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {args.out}")
    await db.close_pool()


if __name__ == "__main__":
    asyncio.run(main())
