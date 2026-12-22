"""FastAPI app: tenants, documents (background ingestion), SSE query, health, and the demo UI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db
from app.bodylimit import BodySizeLimitMiddleware
from app.config import get_settings
from app.guards import limiter, require_spend, spend_today
from app.ingest import worker
from app.ingest.parsers import ParseError, kind_for
from app.pipeline import query_graph
from app.security import Tenant, client_ip, create_tenant, current_tenant, tenant_for_key

log = logging.getLogger("rag")
ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).with_name("static")
VERSION = "1.0.0"


async def enqueue_document(tenant: Tenant, filename: str, data: bytes, chunking: str) -> tuple[dict, bool]:
    """Insert document + job. Returns (document row, created). Duplicate content is de-duplicated."""
    sha = hashlib.sha256(data).hexdigest()
    async with db.tenant_conn(tenant.id) as conn:
        existing = await (await conn.execute(
            "SELECT id, status FROM documents WHERE sha256 = %s", (sha,))).fetchone()
        if existing:
            return existing, False
        doc = await (await conn.execute(
            """INSERT INTO documents (tenant_id, filename, content_type, size_bytes, sha256, chunking, raw)
               VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id, status""",
            (tenant.id, filename, kind_for(filename), len(data), sha, chunking, data))).fetchone()
        await conn.execute("INSERT INTO jobs (tenant_id, document_id) VALUES (%s, %s)", (tenant.id, doc["id"]))
    worker.notify()
    return doc, True


async def seed_demo() -> None:
    s = get_settings()
    if not (s.seed_demo and s.demo_api_key):
        return
    tenant = await tenant_for_key(s.demo_api_key)
    if tenant is None:
        try:
            tenant, _ = await create_tenant("Demo: Helioscope Energy", api_key=s.demo_api_key,
                                            is_demo=True, read_only=True)
        except psycopg.errors.UniqueViolation:  # another replica seeded it first
            tenant = await tenant_for_key(s.demo_api_key)
    for path in sorted((ROOT / "demo_data").glob("*.*")):
        await enqueue_document(tenant, path.name, path.read_bytes(), "recursive")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if s.run_migrations:
        await db.migrate(s)
    await db.open_pool(s)
    if s.embedding_provider != "hash":
        from app.embeddings import warmup

        await asyncio.to_thread(warmup)  # load ONNX models before taking traffic
    await seed_demo()
    stop = asyncio.Event()
    task = asyncio.create_task(worker.worker_loop(stop))
    yield
    stop.set()
    worker.notify()
    await asyncio.wait_for(task, timeout=10)
    await db.close_pool()


app = FastAPI(title="TenantVault - multi-tenant RAG", version=VERSION, lifespan=lifespan)
app.add_middleware(BodySizeLimitMiddleware, upload_limit=lambda: int(get_settings().max_upload_mb * 1024 * 1024))


# ---------------------------------------------------------------------------------- tenants
class TenantIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)


@app.post("/tenants", status_code=201)
async def post_tenant(body: TenantIn, request: Request, x_admin_token: str | None = Header(default=None)):
    s = get_settings()
    is_admin = bool(s.admin_token) and x_admin_token == s.admin_token
    if not is_admin:
        if not s.public_signup:
            raise HTTPException(403, detail="tenant signup is disabled")
        limiter.check(f"signup:{client_ip(request)}", s.signup_rate_per_hour, 3600)
    async with db.system_conn() as conn:
        n = (await (await conn.execute("SELECT count(*) AS n FROM tenants")).fetchone())["n"]
    if n >= s.max_tenants and not is_admin:
        raise HTTPException(503, detail="demo tenant capacity reached")
    tenant, key = await create_tenant(body.name)
    return {"tenant_id": str(tenant.id), "name": tenant.name, "api_key": key,
            "note": "store this key now; only its hash is kept"}


@app.get("/me")
async def me(tenant: Tenant = Depends(current_tenant)):
    _, mine = await spend_today(tenant.id)
    return {"tenant_id": str(tenant.id), "name": tenant.name, "is_demo": tenant.is_demo,
            "read_only": tenant.read_only, "spend_today_usd": round(mine, 4)}


# -------------------------------------------------------------------------------- documents
@app.post("/documents", status_code=202)
async def post_document(file: UploadFile = File(...), chunking: Literal["recursive", "semantic"] = Form("recursive"),
                        tenant: Tenant = Depends(current_tenant)):
    s = get_settings()
    if tenant.read_only:
        raise HTTPException(403, detail="the shared demo tenant is read-only; create your own tenant to upload")
    try:
        kind_for(file.filename or "")
    except ParseError as e:
        raise HTTPException(415, detail=str(e)) from e
    limiter.check(f"upload:{tenant.id}", s.upload_rate_per_hour, 3600)
    limit = int(s.max_upload_mb * 1024 * 1024)
    buf = bytearray()
    while chunk := await file.read(64 * 1024):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, detail=f"file exceeds {s.max_upload_mb} MB limit")
    if not buf:
        raise HTTPException(400, detail="empty file")
    async with db.tenant_conn(tenant.id) as conn:
        n = (await (await conn.execute("SELECT count(*) AS n FROM documents")).fetchone())["n"]
    if n >= s.max_docs_per_tenant:
        raise HTTPException(409, detail=f"tenant document limit ({s.max_docs_per_tenant}) reached; delete one first")
    doc, created = await enqueue_document(tenant, file.filename, bytes(buf), chunking)
    return JSONResponse(status_code=202 if created else 200,
                        content={"document_id": str(doc["id"]), "status": doc["status"], "duplicate": not created,
                                 "status_url": f"/documents/{doc['id']}/status"})


DOC_COLS = ("id, filename, content_type, size_bytes, chunking, status, stage, error, chunk_count, "
            "entity_count, relation_count, created_at, updated_at")


def _doc_json(row: dict) -> dict:
    out = dict(row)
    out["id"] = str(out["id"])
    out["created_at"] = out["created_at"].isoformat()
    out["updated_at"] = out["updated_at"].isoformat()
    return out


@app.get("/documents")
async def list_documents(tenant: Tenant = Depends(current_tenant)):
    async with db.tenant_conn(tenant.id) as conn:
        rows = await (await conn.execute(f"SELECT {DOC_COLS} FROM documents ORDER BY created_at")).fetchall()
    return [_doc_json(r) for r in rows]


@app.get("/documents/{doc_id}/status")
async def document_status(doc_id: uuid.UUID, tenant: Tenant = Depends(current_tenant)):
    async with db.tenant_conn(tenant.id) as conn:
        row = await (await conn.execute(f"SELECT {DOC_COLS} FROM documents WHERE id = %s", (doc_id,))).fetchone()
    if row is None:  # other tenants' documents are indistinguishable from missing ones
        raise HTTPException(404, detail="document not found")
    return _doc_json(row)


@app.delete("/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: uuid.UUID, tenant: Tenant = Depends(current_tenant)):
    """Right-to-erasure: chunks, vectors and relations cascade; orphaned entities are removed."""
    if tenant.read_only:
        raise HTTPException(403, detail="the shared demo tenant is read-only")
    async with db.tenant_conn(tenant.id) as conn:
        cur = await conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        if cur.rowcount == 0:
            raise HTTPException(404, detail="document not found")
        await conn.execute("""DELETE FROM entities e WHERE NOT EXISTS
                                (SELECT 1 FROM relations r WHERE r.src_id = e.id OR r.dst_id = e.id)""")


# ------------------------------------------------------------------------------------ query
class QueryIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    mode: Literal["auto", "vector", "graph", "both"] = "auto"
    reranker: Literal["cross-encoder", "claude", "none"] | None = None


def _sse(event: str, data) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n".encode()


@app.post("/query")
async def query(body: QueryIn, tenant: Tenant = Depends(current_tenant)):
    s = get_settings()
    if tenant.is_demo:
        limiter.check("query:demo", s.demo_query_rate_per_min, 60)
    limiter.check(f"query:{tenant.id}", s.query_rate_per_min, 60)
    await require_spend(tenant.id)

    async def events():
        state = {"tenant_id": tenant.id, "question": body.question, "mode": body.mode,
                 "reranker": body.reranker or s.reranker}
        try:
            async for item in query_graph.astream(state, stream_mode="custom"):
                yield _sse(item["event"], item["data"])
        except Exception as e:  # noqa: BLE001 - report to the client instead of cutting the stream
            log.exception("query failed")
            yield _sse("error", {"detail": type(e).__name__ + ": " + str(e)[:300]})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------------- service
@app.get("/health")
async def health():
    s = get_settings()
    try:
        async with db.system_conn() as conn:
            await conn.execute("SELECT 1")
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    total = (await spend_today())[0] if db_ok else None
    body = {"status": "ok" if db_ok else "degraded", "version": VERSION, "db": db_ok,
            "models": {"generation": s.generation_model, "fast": s.fast_model, "embedding": s.embedding_model,
                       "reranker": s.reranker},
            "spend_today_usd": round(total, 4) if total is not None else None,
            "daily_spend_cap_usd": s.daily_spend_cap_usd}
    return JSONResponse(status_code=200 if db_ok else 503, content=body)


@app.get("/config")
async def ui_config():
    s = get_settings()
    return {"demo_api_key": s.demo_api_key, "max_upload_mb": s.max_upload_mb,
            "max_docs_per_tenant": s.max_docs_per_tenant, "public_signup": s.public_signup}


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
