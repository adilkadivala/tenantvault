"""Cross-tenant leak tests. Tenant B must never see, retrieve, modify or infer tenant A's data."""

import uuid

import psycopg
import pytest
import pytest_asyncio

from app import db
from app.retrieval import bm25_search, graph_search, vector_search
from tests.conftest import make_tenant, parse_sse, upload_and_wait

SECRET = "Zephyrquartz"
A_DOC = f"""# Secret plans
Project {SECRET} is led by Orla Byrne. Orla Byrne reports to Malik Haddad.
The {SECRET} launch code is 7719-ALPHA and the budget is EUR 3 million.
"""
B_DOC = """# Public notes
Project Bluefin is led by Chen Wei. Bluefin ships in May.
"""


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def two_tenants(client):
    a_id, a_h = await make_tenant(client, "tenant-a")
    b_id, b_h = await make_tenant(client, "tenant-b")
    a_doc = await upload_and_wait(client, a_h, "a.md", A_DOC)
    await upload_and_wait(client, b_h, "b.md", B_DOC)
    return {"a": (a_id, a_h, a_doc), "b": (b_id, b_h)}


async def test_query_never_returns_other_tenants_chunks(client, two_tenants):
    a_id, _, a_doc = two_tenants["a"]
    _, b_h = two_tenants["b"]
    r = await client.post("/query", headers=b_h, json={"question": f"What is the {SECRET} launch code?"})
    assert r.status_code == 200
    events = parse_sse(r.text)
    sources = next(d for e, d in events if e == "sources")
    assert all(s["document_id"] != a_doc for s in sources)
    assert all(SECRET not in s["content"] for s in sources)
    assert "7719" not in r.text


async def test_retrievers_are_scoped(two_tenants):
    a_id, _, _ = two_tenants["a"]
    b_id, _ = two_tenants["b"]
    for hits in (await bm25_search(b_id, SECRET, 50), await vector_search(b_id, SECRET, 50)):
        assert all(SECRET not in h.content for h in hits)
    g = await graph_search(b_id, ["Orla Byrne", f"Project {SECRET}"])
    assert g.matched == [] and g.facts == [] and g.hits == []
    # Sanity: the same calls DO find it for tenant A, so the test is not vacuous.
    assert any(SECRET in h.content for h in await bm25_search(a_id, SECRET, 5))
    assert (await graph_search(a_id, ["Orla Byrne"])).matched


async def test_document_endpoints_hide_other_tenants(client, two_tenants):
    _, _, a_doc = two_tenants["a"]
    _, b_h = two_tenants["b"]
    assert (await client.get(f"/documents/{a_doc}/status", headers=b_h)).status_code == 404
    assert (await client.delete(f"/documents/{a_doc}", headers=b_h)).status_code == 404
    listed = (await client.get("/documents", headers=b_h)).json()
    assert a_doc not in {d["id"] for d in listed}


async def test_rls_blocks_raw_sql(two_tenants):
    a_id, _, a_doc = two_tenants["a"]
    b_id, _ = two_tenants["b"]
    # No tenant set => fail closed: zero rows from every tenant table.
    async with db.system_conn() as conn:
        for table in ("documents", "chunks", "entities", "relations"):
            n = (await (await conn.execute(f"SELECT count(*) AS n FROM {table}")).fetchone())["n"]
            assert n == 0, table
    # Tenant B session, explicitly asking for A's rows.
    async with db.tenant_conn(b_id) as conn:
        n = (await (await conn.execute("SELECT count(*) AS n FROM chunks WHERE tenant_id = %s",
                                       (a_id,))).fetchone())["n"]
        assert n == 0
        cur = await conn.execute("UPDATE documents SET filename = 'pwned' WHERE id = %s", (a_doc,))
        assert cur.rowcount == 0
    # Writing a row stamped with A's tenant_id from B's session violates WITH CHECK.
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        async with db.tenant_conn(b_id) as conn:
            await conn.execute(
                "INSERT INTO entities (tenant_id, name, norm_name) VALUES (%s, 'x', %s)", (a_id, uuid.uuid4().hex))


async def test_tenant_setting_does_not_leak_across_pooled_connections(two_tenants):
    a_id, _, _ = two_tenants["a"]
    async with db.tenant_conn(a_id) as conn:
        assert (await (await conn.execute("SELECT count(*) AS n FROM chunks")).fetchone())["n"] > 0
    # Same pool, next checkout, no tenant: the SET LOCAL died with the transaction.
    for _ in range(5):
        async with db.system_conn() as conn:
            row = await (await conn.execute("SELECT current_setting('app.tenant_id', true) AS t")).fetchone()
            assert not row["t"]


async def test_app_role_cannot_bypass_rls(app):
    await db.assert_rls_effective()
    async with db.system_conn() as conn:
        row = await (await conn.execute(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")).fetchone()
    assert not row["rolsuper"] and not row["rolbypassrls"]
