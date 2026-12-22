"""Regression tests for the review fixes: LLM failure handling, early body-size limit,
spoof-proof client IP and the separate demo-tenant spend cap."""

import anthropic
import httpx
import pytest

from app import db
from app.config import get_settings
from app.llm import ClaudeLLM, FakeLLM, LLMUnavailable, set_llm
from app.security import create_tenant
from tests.conftest import make_tenant, parse_sse, upload_and_wait

DOC = "# Team\nMaya Chen leads the Platform Team. The Platform Team built Project Aurora.\n"


class ExtractionDown(FakeLLM):
    async def extract_graph(self, tenant_id, chunks):
        raise LLMUnavailable("APIConnectionError: simulated outage")


@pytest.fixture
def broken_extraction():
    set_llm(ExtractionDown())
    yield
    set_llm(None)


async def test_graph_extraction_failure_keeps_document_searchable(client, broken_extraction):
    _, h = await make_tenant(client)
    doc_id = await upload_and_wait(client, h, "team.md", DOC)  # asserts status == ready
    status = (await client.get(f"/documents/{doc_id}/status", headers=h)).json()
    assert status["chunk_count"] >= 1 and status["entity_count"] == 0
    assert "graph extraction stopped early" in status["error"]
    r = await client.post("/query", headers=h, json={"question": "Who built Project Aurora?", "mode": "vector"})
    sources = next(d for e, d in parse_sse(r.text) if e == "sources")
    assert any("Project Aurora" in s["content"] for s in sources)


class _RaisingMessages:
    def __init__(self, exc):
        self.exc = exc

    async def create(self, **_):
        raise self.exc


def _claude_with_error(exc) -> ClaudeLLM:
    llm = ClaudeLLM()
    llm.client = type("C", (), {"messages": _RaisingMessages(exc)})()
    return llm


API_ERRORS = [
    anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")),
    TypeError("Could not resolve authentication method. Expected one of api_key, auth_token"),
]


@pytest.mark.parametrize("exc", API_ERRORS, ids=["connection", "no-credentials"])
async def test_analyze_and_rerank_degrade_on_api_errors(exc):
    llm = _claude_with_error(exc)
    a = await llm.analyze("00000000-0000-0000-0000-000000000000", "Who leads Atlas?")
    assert a.route == "both" and a.rewrites == [] and "unavailable" in a.reason
    assert await llm.rerank("00000000-0000-0000-0000-000000000000", "q", ["a", "b"]) == [0.0, 0.0]
    with pytest.raises(LLMUnavailable):  # extraction surfaces it; the worker decides what to do
        await llm.extract_graph("00000000-0000-0000-0000-000000000000", ["x"])


async def test_unrelated_type_errors_are_not_swallowed():
    llm = _claude_with_error(TypeError("unexpected keyword argument 'foo'"))
    with pytest.raises(TypeError):
        await llm.analyze("00000000-0000-0000-0000-000000000000", "q")


async def _doc_count(tid) -> int:
    async with db.tenant_conn(tid) as conn:
        return (await (await conn.execute("SELECT count(*) AS n FROM documents")).fetchone())["n"]


async def test_oversized_upload_rejected_before_parsing(client):
    tid, h = await make_tenant(client)
    too_big = int(get_settings().max_upload_mb * 1024 * 1024) + 200 * 1024
    # Declared length: rejected from the header alone.
    r = await client.post("/documents", headers={**h, "content-type": "multipart/form-data; boundary=x",
                                                 "content-length": str(too_big)}, content=b"--x--")
    assert r.status_code == 413
    # Chunked body with no Content-Length: counted while streaming and cut off.

    async def chunks():  # a well-formed multipart file part that just never ends
        yield (b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.md"\r\n'
               b"Content-Type: text/markdown\r\n\r\n")
        for _ in range(too_big // (32 * 1024) + 1):
            yield b"a" * (32 * 1024)

    r = await client.post("/documents", headers={**h, "content-type": "multipart/form-data; boundary=x"},
                          content=chunks())
    assert r.status_code == 413
    assert await _doc_count(tid) == 0


async def test_json_endpoints_have_small_body_limit(client):
    _, h = await make_tenant(client)
    r = await client.post("/query", headers={**h, "content-type": "application/json"},
                          content=b'{"question": "' + b"a" * 100_000 + b'"}')
    assert r.status_code == 413


async def test_spoofed_forwarded_for_does_not_bypass_signup_limit(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "signup_rate_per_hour", 1)
    monkeypatch.setattr(get_settings(), "client_ip_header", None)
    codes = [(await client.post("/tenants", json={"name": "x"}, headers={"x-forwarded-for": f"10.0.0.{i}"}))
             .status_code for i in range(2)]
    assert codes == [201, 429]


async def test_configured_proxy_header_is_used(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "signup_rate_per_hour", 1)
    monkeypatch.setattr(get_settings(), "client_ip_header", "fly-client-ip")
    codes = [(await client.post("/tenants", json={"name": "x"}, headers={"fly-client-ip": f"10.0.0.{i}"}))
             .status_code for i in range(2)]
    assert codes == [201, 201]


async def test_demo_tenant_has_its_own_spend_cap(client):
    s = get_settings()
    spent = (s.tenant_daily_spend_cap_usd + s.demo_tenant_daily_spend_cap_usd) / 2  # between the two caps
    demo, demo_key = await create_tenant("demo-cap", is_demo=True, read_only=True)
    normal_id, normal_h = await make_tenant(client)
    async with db.system_conn() as conn:
        for tid in (demo.id, normal_id):
            await conn.execute("INSERT INTO usage_daily (tenant_id, cost_usd) VALUES (%s, %s)", (tid, spent))
    try:
        assert (await client.post("/query", headers={"X-API-Key": demo_key},
                                  json={"question": "anything"})).status_code == 200
        r = await client.post("/query", headers=normal_h, json={"question": "anything"})
        assert r.status_code == 429 and "tenant" in r.json()["detail"]
    finally:
        async with db.system_conn() as conn:
            await conn.execute("DELETE FROM usage_daily WHERE tenant_id = ANY(%s)", ([str(demo.id), str(normal_id)],))
