"""Test setup: real Postgres (docker compose `db` service), fake LLM, hash embeddings, no network.

A throwaway database `rag_test` is created on the compose server so dev data is untouched.
"""

import asyncio
import os
import uuid

import psycopg
import pytest
import pytest_asyncio

ADMIN = os.environ.get("TEST_ADMIN_URL", "postgresql://postgres:postgres@localhost:5446/postgres")
TEST_DB = "rag_test"

os.environ.update({
    "DATABASE_URL": ADMIN.rsplit("/", 1)[0] + f"/{TEST_DB}",
    "LLM_MODE": "fake",
    "EMBEDDING_PROVIDER": "hash",
    "RERANKER": "none",
    "SEED_DEMO": "false",
    "DEMO_API_KEY": "",
    "APP_DB_USER": "rag_app_test",
    "APP_DB_PASSWORD": "rag_app_test_pw",
    "QUERY_RATE_PER_MIN": "1000",
    "UPLOAD_RATE_PER_HOUR": "1000",
    "SIGNUP_RATE_PER_HOUR": "1000",
    "MAX_UPLOAD_MB": "0.05",
})


def _recreate_db() -> None:
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        conn.execute(f"CREATE DATABASE {TEST_DB}")


@pytest_asyncio.fixture(scope="session")
async def app():
    _recreate_db()
    from app.main import app as fastapi_app

    async with fastapi_app.router.lifespan_context(fastapi_app):
        yield fastapi_app


@pytest_asyncio.fixture(scope="session")
async def client(app):
    import httpx

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_limits():
    from app.guards import limiter

    limiter.reset()


async def make_tenant(client, name=None) -> tuple[str, dict]:
    r = await client.post("/tenants", json={"name": name or f"t-{uuid.uuid4().hex[:6]}"})
    assert r.status_code == 201, r.text
    body = r.json()
    return body["tenant_id"], {"Authorization": f"Bearer {body['api_key']}"}


async def upload_and_wait(client, headers, filename: str, text: str, chunking="recursive") -> str:
    r = await client.post("/documents", headers=headers, files={"file": (filename, text.encode())},
                          data={"chunking": chunking})
    assert r.status_code in (200, 202), r.text
    doc_id = r.json()["document_id"]
    for _ in range(200):
        s = (await client.get(f"/documents/{doc_id}/status", headers=headers)).json()
        if s["status"] in ("ready", "failed"):
            assert s["status"] == "ready", s
            return doc_id
        await asyncio.sleep(0.05)
    raise AssertionError("ingestion did not finish")


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    import json

    out = []
    for block in raw.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out
