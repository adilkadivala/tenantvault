"""ASGI middleware that caps request body size before any parsing happens.

Starlette parses a multipart body completely (spooling files to disk) before the route handler
runs, so a size check inside the handler comes too late: a client could still push gigabytes to
the server's disk. This middleware rejects early:
- a declared Content-Length above the limit gets 413 without reading the body;
- a chunked body (no Content-Length) is counted as it streams and aborted at the limit.
"""

from __future__ import annotations

import json
from typing import Callable

from starlette.exceptions import HTTPException

MULTIPART_OVERHEAD = 64 * 1024  # boundaries, part headers and the small form fields
DEFAULT_LIMIT = 64 * 1024  # JSON endpoints: questions and tenant names are tiny


class _TooLarge(HTTPException):
    """An HTTPException, so if it is raised while the route parses the body, Starlette's exception
    middleware turns it into a clean 413 instead of a 500."""

    def __init__(self, limit: int):
        super().__init__(413, detail=f"request body exceeds {limit // 1024} KB")


class BodySizeLimitMiddleware:
    def __init__(self, app, upload_limit: Callable[[], int], upload_paths: tuple[str, ...] = ("/documents",)):
        self.app = app
        self.upload_limit = upload_limit  # callable so tests and env changes are picked up
        self.upload_paths = upload_paths

    def _limit_for(self, path: str) -> int:
        if path in self.upload_paths:
            return self.upload_limit() + MULTIPART_OVERHEAD
        return DEFAULT_LIMIT

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        limit = self._limit_for(scope["path"])
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    return await _reject(send, limit)
            except ValueError:
                return await _reject(send, limit, status=400, detail="invalid Content-Length")

        received = 0
        started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _TooLarge(limit)
            return message

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _TooLarge:
            if not started:
                await _reject(send, limit)


async def _reject(send, limit: int, status: int = 413, detail: str | None = None) -> None:
    body = json.dumps({"detail": detail or f"request body exceeds {limit // 1024} KB"}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": body})
