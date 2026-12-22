"""Background ingestion: a Postgres-backed job queue drained by an in-process asyncio worker.

Jobs survive restarts (they live in the `jobs` table). Claiming uses FOR UPDATE SKIP LOCKED, so the
same code scales to several worker processes. A job stuck in `running` for > 10 min is re-claimed.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid

from app.config import get_settings
from app.db import system_conn, tenant_conn
from app.embeddings import embed_documents
from app.guards import spend_allowed
from app.ingest.chunking import chunk
from app.ingest.parsers import ParseError, parse
from app.llm import get_llm

log = logging.getLogger(__name__)
_wake = asyncio.Event()
MAX_ATTEMPTS = 3
EXTRACT_BATCH = 6


def notify() -> None:
    _wake.set()


def norm_name(name: str) -> str:
    n = re.sub(r"[^a-z0-9 ]+", " ", name.lower())
    n = re.sub(r"^(the|a|an) ", "", n.strip())
    return re.sub(r"\s+", " ", n).strip()


async def _set_stage(tenant_id, doc_id, stage: str, **cols) -> None:
    sets = ", ".join(["stage = %s", "updated_at = now()"] + [f"{k} = %s" for k in cols])
    async with tenant_conn(tenant_id) as conn:
        await conn.execute(f"UPDATE documents SET {sets} WHERE id = %s", (stage, *cols.values(), doc_id))


async def claim_job() -> dict | None:
    async with system_conn() as conn:
        return await (await conn.execute(
            """UPDATE jobs SET status = 'running', attempts = attempts + 1, started_at = now()
               WHERE id = (
                 SELECT id FROM jobs
                 WHERE (status = 'queued' OR (status = 'running' AND started_at < now() - interval '10 minutes'))
                   AND attempts < %s
                 ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1)
               RETURNING id, tenant_id, document_id, attempts""", (MAX_ATTEMPTS,))).fetchone()


async def finish_job(job_id: int, status: str) -> None:
    async with system_conn() as conn:
        await conn.execute("UPDATE jobs SET status = %s WHERE id = %s", (status, job_id))


async def process_document(tenant_id: uuid.UUID, doc_id: uuid.UUID) -> None:
    s = get_settings()
    async with tenant_conn(tenant_id) as conn:
        doc = await (await conn.execute(
            "SELECT filename, raw, chunking FROM documents WHERE id = %s", (doc_id,))).fetchone()
        if doc is None or doc["raw"] is None:
            raise ParseError("document vanished or has no content")
        await conn.execute("UPDATE documents SET status = 'processing', stage = 'parsing', error = NULL, "
                           "updated_at = now() WHERE id = %s", (doc_id,))
        # Re-runs start clean (idempotent retries).
        await conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

    parsed = parse(bytes(doc["raw"]), doc["filename"], s.max_pdf_pages)
    await _set_stage(tenant_id, doc_id, "chunking")
    chunks = await chunk(parsed, doc["chunking"], s.chunk_size, s.chunk_overlap)
    if not chunks:
        raise ParseError("no text chunks produced")

    await _set_stage(tenant_id, doc_id, "embedding")
    vectors = await embed_documents([c.embedding_text(doc["filename"]) for c in chunks])
    chunk_ids = [uuid.uuid4() for _ in chunks]
    async with tenant_conn(tenant_id) as conn:
        async with conn.cursor() as cur:
            await cur.executemany(
                """INSERT INTO chunks (id, tenant_id, document_id, ord, content, section, page, embedding, tsv, doc_len)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                           to_tsvector('english', %s),
                           (SELECT coalesce(sum(array_length(positions, 1)), 0)
                              FROM unnest(to_tsvector('english', %s))))""",
                [(cid, tenant_id, doc_id, c.ord, c.content, c.section, c.page, vec,
                  f"{c.section or ''} {c.content}", f"{c.section or ''} {c.content}")
                 for cid, c, vec in zip(chunk_ids, chunks, vectors)],
            )
        await conn.execute("UPDATE documents SET chunk_count = %s, updated_at = now() WHERE id = %s",
                           (len(chunks), doc_id))

    # GraphRAG-lite extraction. Bounded per document and skipped when the spend cap is hit:
    # the document stays searchable by vector/BM25 either way.
    await _set_stage(tenant_id, doc_id, "extracting_graph")
    n_ent = n_rel = 0
    limit = min(len(chunks), s.graph_extraction_max_chunks)
    graph_note = None
    for start in range(0, limit, EXTRACT_BATCH):
        ok, why = await spend_allowed(tenant_id)
        if not ok:
            graph_note = f"graph extraction stopped early: {why}"
            break
        batch = list(range(start, min(start + EXTRACT_BATCH, limit)))
        try:
            ex = await get_llm().extract_graph(tenant_id, [chunks[i].content for i in batch])
        except Exception as e:  # noqa: BLE001 - LLM failure must not fail an already-indexed document
            log.warning("graph extraction failed for document %s: %s", doc_id, e)
            graph_note = f"graph extraction stopped early ({type(e).__name__}); text search still works"
            break
        e, r = await store_graph(tenant_id, ex, [chunk_ids[i] for i in batch])
        n_ent, n_rel = n_ent + e, n_rel + r
    if limit < len(chunks) and not graph_note:
        graph_note = f"graph built from the first {limit} of {len(chunks)} chunks (demo limit)"

    async with tenant_conn(tenant_id) as conn:
        await conn.execute(
            """UPDATE documents SET status = 'ready', stage = NULL, raw = NULL, error = %s,
                 entity_count = %s, relation_count = %s, updated_at = now() WHERE id = %s""",
            (graph_note, n_ent, n_rel, doc_id))


async def store_graph(tenant_id, ex, batch_chunk_ids: list[uuid.UUID]) -> tuple[int, int]:
    ids: dict[str, uuid.UUID] = {}
    async with tenant_conn(tenant_id) as conn:
        for ent in ex.entities:
            n = norm_name(ent.get("name", ""))
            if not n or len(n) > 200:
                continue
            row = await (await conn.execute(
                """INSERT INTO entities (tenant_id, name, norm_name, type, description)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (tenant_id, norm_name) DO UPDATE
                     SET description = coalesce(entities.description, EXCLUDED.description)
                   RETURNING id""",
                (tenant_id, ent["name"].strip(), n, (ent.get("type") or "other")[:40],
                 (ent.get("description") or "")[:500]))).fetchone()
            ids[n] = row["id"]
        rels = 0
        for rel in ex.relations:
            src, dst = ids.get(norm_name(rel.get("source", ""))), ids.get(norm_name(rel.get("target", "")))
            idx = rel.get("chunk", -1)
            if not src or not dst or src == dst or not (0 <= idx < len(batch_chunk_ids)):
                continue
            await conn.execute(
                "INSERT INTO relations (tenant_id, src_id, dst_id, relation, chunk_id) VALUES (%s, %s, %s, %s, %s)",
                (tenant_id, src, dst, rel["relation"].strip().lower()[:80], batch_chunk_ids[idx]))
            rels += 1
    return len(ids), rels


async def run_one() -> bool:
    job = await claim_job()
    if not job:
        return False
    tid, did = job["tenant_id"], job["document_id"]
    try:
        await process_document(tid, did)
        await finish_job(job["id"], "done")
    except Exception as e:  # noqa: BLE001 - surface any failure on the document
        permanent = isinstance(e, ParseError) or job["attempts"] >= MAX_ATTEMPTS
        log.exception("ingest job %s failed (permanent=%s)", job["id"], permanent)
        await finish_job(job["id"], "failed" if permanent else "queued")
        async with tenant_conn(tid) as conn:
            await conn.execute(
                "UPDATE documents SET status = %s, stage = NULL, error = %s, updated_at = now() WHERE id = %s",
                ("failed" if permanent else "queued", str(e)[:500], did))
    return True


async def worker_loop(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            while await run_one():
                pass
        except Exception:  # noqa: BLE001 - keep the worker alive (e.g. transient DB errors)
            log.exception("worker iteration failed")
        _wake.clear()
        try:
            await asyncio.wait_for(_wake.wait(), timeout=2.0)
        except TimeoutError:
            pass
