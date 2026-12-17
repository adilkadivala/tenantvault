"""End-to-end API behaviour with the fake LLM: ingestion, SSE query, graph route, demo guards."""

from app import db
from app.config import get_settings
from app.security import create_tenant
from tests.conftest import make_tenant, parse_sse, upload_and_wait

DOC = """# Org chart
Maya Chen leads the Platform Team. The Platform Team built Project Aurora.

# Reporting
The Platform Team reports to Daniel Okafor. Daniel Okafor is the CTO.

# Aurora
Project Aurora is a scheduling engine released in 2024. It runs on Kubernetes.
"""


async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["db"] is True


async def test_auth_required(client):
    assert (await client.get("/documents")).status_code == 401
    assert (await client.get("/documents", headers={"X-API-Key": "rk_nope"})).status_code == 401


async def test_ingest_and_query_streams_citations(client):
    _, h = await make_tenant(client)
    doc_id = await upload_and_wait(client, h, "org.md", DOC)
    status = (await client.get(f"/documents/{doc_id}/status", headers=h)).json()
    assert status["chunk_count"] >= 1 and status["entity_count"] >= 3 and status["relation_count"] >= 1

    r = await client.post("/query", headers=h, json={"question": "Who does Maya Chen's team report to?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [e for e, _ in events]
    assert names[0] == "route" and "sources" in names and "token" in names and names[-1] == "done"
    route = events[0][1]
    assert route["route"] in ("graph", "both") and "Maya Chen" in route["entities"]
    graph_evt = next(d for e, d in events if e == "graph")
    assert graph_evt["matched_entities"]
    done = events[-1][1]
    assert done["cited"] and not done["refused"]


async def test_vector_mode_skips_graph(client):
    _, h = await make_tenant(client)
    await upload_and_wait(client, h, "org.md", DOC)
    r = await client.post("/query", headers=h, json={"question": "What runs on Kubernetes?", "mode": "vector"})
    names = [e for e, _ in parse_sse(r.text)]
    assert "graph" not in names and "sources" in names


async def test_empty_tenant_refuses_without_llm(client):
    _, h = await make_tenant(client)
    r = await client.post("/query", headers=h, json={"question": "What is the launch date?"})
    done = parse_sse(r.text)[-1][1]
    assert done["refused"] and done["stop_reason"] == "no_context"


async def test_semantic_chunking_and_duplicate_upload(client):
    _, h = await make_tenant(client)
    await upload_and_wait(client, h, "org.md", DOC, chunking="semantic")
    r = await client.post("/documents", headers=h, files={"file": ("again.md", DOC.encode())})
    assert r.status_code == 200 and r.json()["duplicate"] is True


async def test_delete_document_erases_chunks_and_graph(client):
    tid, h = await make_tenant(client)
    doc_id = await upload_and_wait(client, h, "org.md", DOC)
    assert (await client.delete(f"/documents/{doc_id}", headers=h)).status_code == 204
    async with db.tenant_conn(tid) as conn:
        for t in ("chunks", "relations", "entities"):
            assert (await (await conn.execute(f"SELECT count(*) AS n FROM {t}")).fetchone())["n"] == 0


async def test_upload_limits(client):
    _, h = await make_tenant(client)
    big = b"a" * int(get_settings().max_upload_mb * 1024 * 1024 + 10)
    assert (await client.post("/documents", headers=h, files={"file": ("big.md", big)})).status_code == 413
    assert (await client.post("/documents", headers=h, files={"file": ("x.exe", b"MZ")})).status_code == 415
    assert (await client.post("/documents", headers=h, files={"file": ("e.md", b"")})).status_code == 400


async def test_unparseable_pdf_fails_cleanly(client):
    _, h = await make_tenant(client)
    r = await client.post("/documents", headers=h, files={"file": ("bad.pdf", b"%PDF-1.4 not really")})
    doc_id = r.json()["document_id"]
    import asyncio

    for _ in range(100):
        s = (await client.get(f"/documents/{doc_id}/status", headers=h)).json()
        if s["status"] == "failed":
            break
        await asyncio.sleep(0.05)
    assert s["status"] == "failed" and s["error"]


async def test_read_only_demo_tenant(client):
    _, key = await create_tenant("demo", is_demo=True, read_only=True)
    h = {"X-API-Key": key}
    r = await client.post("/documents", headers=h, files={"file": ("a.md", b"# hi\nthere")})
    assert r.status_code == 403


async def test_query_rate_limit(client, monkeypatch):
    _, h = await make_tenant(client)
    monkeypatch.setattr(get_settings(), "query_rate_per_min", 2)
    codes = [(await client.post("/query", headers=h, json={"question": "hello there"})).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]


async def test_signup_rate_limit(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "signup_rate_per_hour", 1)
    assert (await client.post("/tenants", json={"name": "x"})).status_code == 201
    assert (await client.post("/tenants", json={"name": "y"})).status_code == 429


async def test_spend_cap_blocks_queries(client):
    tid, h = await make_tenant(client)
    async with db.system_conn() as conn:
        await conn.execute("INSERT INTO usage_daily (tenant_id, cost_usd) VALUES (%s, %s)",
                           (tid, get_settings().tenant_daily_spend_cap_usd + 1))
    r = await client.post("/query", headers=h, json={"question": "anything at all"})
    assert r.status_code == 429 and "budget" in r.json()["detail"]
    async with db.system_conn() as conn:
        await conn.execute("DELETE FROM usage_daily WHERE tenant_id = %s", (tid,))
