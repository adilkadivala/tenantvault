"""Retrievers. None of these queries mention tenant_id: RLS (via tenant_conn) scopes every row."""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from app.db import tenant_conn
from app.embeddings import embed_query

CHUNK_COLS = "c.id, c.document_id, c.ord, c.content, c.section, c.page, d.filename"


@dataclass
class Hit:
    id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    content: str
    section: str | None
    page: int | None
    ord: int
    scores: dict = field(default_factory=dict)  # retriever name -> rank/score, for the UI/debugging
    rrf: float = 0.0
    rerank: float | None = None
    via_graph: bool = False

    def label(self) -> str:
        s = self.filename + (f" > {self.section}" if self.section else "")
        return s + (f" (p. {self.page})" if self.page else "")


def _hit(row: dict) -> Hit:
    return Hit(id=row["id"], document_id=row["document_id"], filename=row["filename"], content=row["content"],
               section=row["section"], page=row["page"], ord=row["ord"])


async def vector_search(tenant_id, query: str, k: int) -> list[Hit]:
    vec = await embed_query(query)
    async with tenant_conn(tenant_id) as conn:
        # With RLS the HNSW scan is a filtered scan; iterative_scan keeps walking the graph until
        # k rows survive the tenant filter (pgvector >= 0.8), so small tenants don't get 0 rows.
        await conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
        rows = await (await conn.execute(
            f"""SELECT * FROM (
                  SELECT {CHUNK_COLS}, c.embedding <=> %s::vector AS dist
                  FROM chunks c JOIN documents d ON d.id = c.document_id
                  ORDER BY c.embedding <=> %s::vector LIMIT %s) t
                ORDER BY dist""", (vec, vec, k))).fetchall()
    hits = []
    for r in rows:
        h = _hit(r)
        h.scores["vector_sim"] = round(1 - float(r["dist"]), 4)
        hits.append(h)
    return hits


# Okapi BM25 computed in SQL over the tsvector column (k1=1.2, b=0.75).
# Postgres' built-in ts_rank has no IDF or length normalisation, so we compute BM25 ourselves:
# tf from tsvector positions, df / N / avgdl from the tenant's own chunks (RLS scopes the stats too,
# so one tenant's corpus never shifts another tenant's IDF).
BM25_SQL = f"""
WITH q AS (
    SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('english', %(q)s))) AS term
), orq AS (
    SELECT string_agg(quote_literal(term), ' | ')::tsquery AS tq FROM q
), stats AS (
    SELECT count(*)::float8 AS n, greatest(avg(doc_len), 1)::float8 AS avgdl FROM chunks
), df AS (
    SELECT q.term, (SELECT count(*) FROM chunks c WHERE c.tsv @@ quote_literal(q.term)::tsquery)::float8 AS df
    FROM q
), cand AS (
    SELECT c.id, c.tsv, c.doc_len FROM chunks c, orq WHERE c.tsv @@ orq.tq
), tf AS (
    SELECT cand.id, cand.doc_len, u.lexeme, coalesce(array_length(u.positions, 1), 1)::float8 AS tf
    FROM cand, unnest(cand.tsv) AS u WHERE u.lexeme IN (SELECT term FROM q)
), scored AS (
    SELECT tf.id,
           sum(ln(1 + (stats.n - df.df + 0.5) / (df.df + 0.5))
               * (tf.tf * 2.2) / (tf.tf + 1.2 * (0.25 + 0.75 * tf.doc_len / stats.avgdl))) AS score
    FROM tf JOIN df ON df.term = tf.lexeme CROSS JOIN stats
    GROUP BY tf.id
)
SELECT {CHUNK_COLS}, s.score
FROM scored s JOIN chunks c ON c.id = s.id JOIN documents d ON d.id = c.document_id
ORDER BY s.score DESC LIMIT %(k)s
"""


async def bm25_search(tenant_id, query: str, k: int) -> list[Hit]:
    async with tenant_conn(tenant_id) as conn:
        rows = await (await conn.execute(BM25_SQL, {"q": query, "k": k})).fetchall()
    hits = []
    for r in rows:
        h = _hit(r)
        h.scores["bm25"] = round(float(r["score"]), 4)
        hits.append(h)
    return hits


def rrf_fuse(ranked_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)), rank from 1.

    Rank-based, so BM25 scores and cosine similarities never need calibrating against each other.
    k=60 (Cormack et al.) damps the advantage of the very top ranks.
    """
    fused: dict[uuid.UUID, Hit] = {}
    score: dict[uuid.UUID, float] = defaultdict(float)
    for hits in ranked_lists:
        for rank, h in enumerate(hits, start=1):
            score[h.id] += 1.0 / (k + rank)
            if h.id in fused:
                fused[h.id].scores.update(h.scores)
                fused[h.id].via_graph |= h.via_graph
            else:
                fused[h.id] = h
    for cid, h in fused.items():
        h.rrf = score[cid]
    return sorted(fused.values(), key=lambda h: h.rrf, reverse=True)


@dataclass
class GraphResult:
    matched: list[str] = field(default_factory=list)
    facts: list[dict] = field(default_factory=list)  # {src, relation, dst, chunk_id, hop}
    hits: list[Hit] = field(default_factory=list)


async def graph_search(tenant_id, entities: list[str], hops: int = 2, max_facts: int = 30,
                       max_chunks: int = 4) -> GraphResult:
    """Entity-centric local search: fuzzy-match question entities, expand N hops, return facts + chunks."""
    from app.ingest.worker import norm_name

    names = [n for n in (norm_name(e) for e in entities) if n]
    res = GraphResult()
    if not names:
        return res
    async with tenant_conn(tenant_id) as conn:
        seeds = await (await conn.execute(
            """SELECT DISTINCT ON (e.id) e.id, e.name FROM unnest(%s::text[]) AS q(name)
               JOIN LATERAL (
                 SELECT id, name, similarity(norm_name, q.name) AS sim FROM entities
                 WHERE norm_name = q.name OR norm_name %% q.name
                    OR (length(q.name) >= 4 AND norm_name LIKE '%%' || q.name || '%%')
                 ORDER BY (norm_name = q.name) DESC, similarity(norm_name, q.name) DESC LIMIT 2
               ) e ON true""", (names,))).fetchall()
        if not seeds:
            return res
        res.matched = [s["name"] for s in seeds]
        facts = await (await conn.execute(
            """WITH RECURSIVE walk(entity_id, hop) AS (
                 SELECT unnest(%s::uuid[]), 0
                 UNION
                 SELECT CASE WHEN r.src_id = w.entity_id THEN r.dst_id ELSE r.src_id END, w.hop + 1
                 FROM walk w JOIN relations r ON r.src_id = w.entity_id OR r.dst_id = w.entity_id
                 WHERE w.hop < %s
               ), reach AS (SELECT entity_id, min(hop) AS hop FROM walk GROUP BY entity_id)
               SELECT DISTINCT ON (s.name, r.relation, t.name)
                      s.name AS src, r.relation, t.name AS dst, r.chunk_id,
                      least(rs.hop, rt.hop) AS hop
               FROM relations r
               JOIN reach rs ON rs.entity_id = r.src_id
               JOIN reach rt ON rt.entity_id = r.dst_id
               JOIN entities s ON s.id = r.src_id
               JOIN entities t ON t.id = r.dst_id
               ORDER BY s.name, r.relation, t.name, hop""",
            ([s["id"] for s in seeds], hops))).fetchall()
        facts = sorted(facts, key=lambda f: f["hop"])[:max_facts]
        res.facts = [dict(f) for f in facts]
        # Evidence chunks, ordered by how close (in hops) and how many facts they support.
        weight: dict[uuid.UUID, float] = defaultdict(float)
        for f in facts:
            weight[f["chunk_id"]] += 1.0 / (1 + f["hop"])
        top = sorted(weight, key=weight.get, reverse=True)[:max_chunks]
        if top:
            rows = await (await conn.execute(
                f"SELECT {CHUNK_COLS} FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)",
                (top,))).fetchall()
            by_id = {r["id"]: r for r in rows}
            for cid in top:
                if cid in by_id:
                    h = _hit(by_id[cid])
                    h.via_graph = True
                    h.scores["graph_weight"] = round(weight[cid], 3)
                    res.hits.append(h)
    return res
