"""Connection pools, migrations and THE tenant-isolation choke point (`tenant_conn`)."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import quote, urlsplit, urlunsplit

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import Settings

log = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None


def app_dsn(settings: Settings) -> str:
    if settings.app_database_url:
        return settings.app_database_url
    parts = urlsplit(settings.database_url)
    host = parts.hostname or "localhost"
    netloc = f"{quote(settings.app_db_user)}:{quote(settings.app_db_password)}@{host}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


async def migrate(settings: Settings) -> None:
    """Run as the owner: create the restricted app role (if we can) and apply schema.sql."""
    role = settings.app_db_user
    async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
        exists = await (await conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))).fetchone()
        if not exists and not settings.app_database_url:
            await conn.execute(
                sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOBYPASSRLS").format(
                    sql.Identifier(role), sql.Literal(settings.app_db_password)
                )
            )
            log.info("created app role %s", role)
        ddl = Path(__file__).with_name("schema.sql").read_text()
        ddl = ddl.replace("{dim}", str(settings.embedding_dim)).replace("{app_role}", f'"{role}"')
        await conn.execute(ddl)
        # pgvector >= 0.8: let HNSW keep scanning until enough rows pass the RLS filter.
        dbname = (await (await conn.execute("SELECT current_database()")).fetchone())[0]
        try:
            await conn.execute(
                sql.SQL("ALTER DATABASE {} SET hnsw.iterative_scan = 'relaxed_order'").format(sql.Identifier(dbname))
            )
        except psycopg.Error as e:  # older pgvector or no privilege: we still re-sort in SQL
            log.warning("could not enable hnsw.iterative_scan: %s", e)


async def _configure(conn: psycopg.AsyncConnection) -> None:
    await register_vector_async(conn)
    conn.row_factory = dict_row


async def open_pool(settings: Settings) -> AsyncConnectionPool:
    global _pool
    _pool = AsyncConnectionPool(app_dsn(settings), min_size=1, max_size=10, configure=_configure, open=False)
    await _pool.open(wait=True)
    await assert_rls_effective()
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def pool() -> AsyncConnectionPool:
    if _pool is None:
        raise RuntimeError("database pool not open")
    return _pool


async def assert_rls_effective() -> None:
    """Refuse to serve if the app role could bypass RLS (superuser or BYPASSRLS)."""
    async with pool().connection() as conn:
        row = await (
            await conn.execute("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
        ).fetchone()
        if row["rolsuper"] or row["rolbypassrls"]:
            raise RuntimeError("app DB role bypasses row-level security; refusing to start")


@asynccontextmanager
async def tenant_conn(tenant_id: uuid.UUID | str) -> AsyncIterator[psycopg.AsyncConnection]:
    """The ONLY way to touch tenant data.

    Opens a transaction and sets app.tenant_id with is_local=true, so the setting dies with the
    transaction and can never leak to the next user of the pooled connection. RLS policies in
    schema.sql read this setting; nothing else in the code filters by tenant.
    """
    tid = str(uuid.UUID(str(tenant_id)))  # validates format
    async with pool().connection() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tid,))
            yield conn


@asynccontextmanager
async def system_conn() -> AsyncIterator[psycopg.AsyncConnection]:
    """Non-tenant tables only (tenants, jobs, usage_daily). RLS makes tenant tables empty here."""
    async with pool().connection() as conn:
        async with conn.transaction():
            yield conn
