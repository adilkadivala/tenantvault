"""Public-demo guards: sliding-window rate limits and a Postgres-backed daily spend cap."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from decimal import Decimal

from fastapi import HTTPException

from app.config import get_settings
from app.db import system_conn

# $ per million tokens: (input, output, cache_read, cache_write_5m)
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
_DEFAULT_PRICE = (4.00, 20.00, 0.20, 5.00)  # unknown model: price as Opus 5.5, never under-count


class RateLimiter:
    """In-process sliding window log. One instance per process.

    Good enough for a single-machine demo. With N replicas use Redis (ZADD/ZREMRANGEBYSCORE in a
    MULTI, or a token bucket in Lua) so the limit is global.
    """

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_s: float) -> None:
        now = time.monotonic()
        q = self._hits[key]
        while q and q[0] <= now - window_s:
            q.popleft()
        if len(q) >= limit:
            retry = int(q[0] + window_s - now) + 1
            raise HTTPException(429, detail=f"rate limit exceeded; retry in {retry}s",
                                headers={"Retry-After": str(retry)})
        q.append(now)

    def reset(self) -> None:
        self._hits.clear()


limiter = RateLimiter()


def cost_usd(model: str, usage) -> Decimal:
    p_in, p_out, p_cr, p_cw = PRICES.get(model, _DEFAULT_PRICE)
    inp = getattr(usage, "input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return Decimal(str((inp * p_in + out * p_out + cr * p_cr + cw * p_cw) / 1_000_000))


async def record_usage(tenant_id: uuid.UUID | str, model: str, usage) -> None:
    cost = cost_usd(model, usage)
    async with system_conn() as conn:
        await conn.execute(
            """INSERT INTO usage_daily (tenant_id, day, input_tokens, output_tokens, cache_read_tokens, cost_usd)
               VALUES (%s, current_date, %s, %s, %s, %s)
               ON CONFLICT (tenant_id, day) DO UPDATE SET
                 input_tokens = usage_daily.input_tokens + EXCLUDED.input_tokens,
                 output_tokens = usage_daily.output_tokens + EXCLUDED.output_tokens,
                 cache_read_tokens = usage_daily.cache_read_tokens + EXCLUDED.cache_read_tokens,
                 cost_usd = usage_daily.cost_usd + EXCLUDED.cost_usd""",
            (str(tenant_id), getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0,
             getattr(usage, "cache_read_input_tokens", 0) or 0, cost),
        )


async def spend_today(tenant_id: uuid.UUID | str | None = None) -> tuple[float, float]:
    """(global_usd, tenant_usd) for today."""
    async with system_conn() as conn:
        row = await (await conn.execute(
            """SELECT coalesce(sum(cost_usd), 0) AS total,
                      coalesce(sum(cost_usd) FILTER (WHERE tenant_id = %s), 0) AS mine
               FROM usage_daily WHERE day = current_date""",
            (str(tenant_id) if tenant_id else None,),
        )).fetchone()
    return float(row["total"]), float(row["mine"])


async def _is_demo(tenant_id: uuid.UUID | str) -> bool:
    async with system_conn() as conn:
        row = await (await conn.execute("SELECT is_demo FROM tenants WHERE id = %s", (str(tenant_id),))).fetchone()
    return bool(row and row["is_demo"])


def tenant_cap(is_demo: bool) -> float:
    """The shared demo tenant serves every visitor, so it gets its own, larger daily budget."""
    s = get_settings()
    return s.demo_tenant_daily_spend_cap_usd if is_demo else s.tenant_daily_spend_cap_usd


async def spend_allowed(tenant_id: uuid.UUID | str) -> tuple[bool, str]:
    s = get_settings()
    total, mine = await spend_today(tenant_id)
    if total >= s.daily_spend_cap_usd:
        return False, "the demo's global daily LLM budget is used up; try again tomorrow (UTC)"
    if mine >= tenant_cap(await _is_demo(tenant_id)):
        return False, "this tenant's daily LLM budget is used up; try again tomorrow (UTC)"
    return True, ""


async def require_spend(tenant_id: uuid.UUID | str) -> None:
    ok, why = await spend_allowed(tenant_id)
    if not ok:
        raise HTTPException(429, detail=why)
