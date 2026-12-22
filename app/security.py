"""Per-tenant API keys.

Keys are 256-bit random tokens, so a single SHA-256 is enough (no slow KDF needed: there is no
dictionary to attack). Only the hash and a short display prefix are stored; the key is shown once.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request

from app.config import get_settings
from app.db import system_conn


def new_api_key() -> str:
    return "rk_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass
class Tenant:
    id: uuid.UUID
    name: str
    is_demo: bool
    read_only: bool
    key_prefix: str


async def create_tenant(name: str, api_key: str | None = None, is_demo: bool = False,
                        read_only: bool = False) -> tuple[Tenant, str]:
    key = api_key or new_api_key()
    async with system_conn() as conn:
        row = await (await conn.execute(
            """INSERT INTO tenants (name, api_key_hash, api_key_prefix, is_demo, read_only)
               VALUES (%s, %s, %s, %s, %s) RETURNING id""",
            (name, hash_key(key), key[:8], is_demo, read_only))).fetchone()
    return Tenant(row["id"], name, is_demo, read_only, key[:8]), key


async def tenant_for_key(key: str) -> Tenant | None:
    h = hash_key(key)
    async with system_conn() as conn:
        row = await (await conn.execute(
            "SELECT id, name, is_demo, read_only, api_key_prefix, api_key_hash FROM tenants WHERE api_key_hash = %s",
            (h,))).fetchone()
    if not row or not hmac.compare_digest(row["api_key_hash"], h):
        return None
    return Tenant(row["id"], row["name"], row["is_demo"], row["read_only"], row["api_key_prefix"])


async def current_tenant(request: Request, authorization: str | None = Header(default=None),
                         x_api_key: str | None = Header(default=None)) -> Tenant:
    key = x_api_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if not key:
        raise HTTPException(401, detail="missing API key (Authorization: Bearer <key> or X-API-Key)")
    tenant = await tenant_for_key(key)
    if tenant is None:
        raise HTTPException(401, detail="invalid API key")
    request.state.tenant = tenant
    return tenant


def client_ip(request: Request) -> str:
    """The caller's IP, for per-IP rate limits.

    Client-supplied headers like X-Forwarded-For are trivially spoofable, so a header is only
    trusted when CLIENT_IP_HEADER names one that the edge proxy always overwrites (on Fly.io:
    `fly-client-ip`). Otherwise the TCP peer address is used.
    """
    header = get_settings().client_ip_header
    if header:
        v = request.headers.get(header)
        if v:
            return v.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
