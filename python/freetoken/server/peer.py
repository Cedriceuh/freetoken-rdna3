"""``--peer URL``: two servers of the same model, one a card, share their queues.

A client that sends to each in turn fills the slower card's queue while the faster one has nothing to do. A request that
would wait here goes on to the other server when that one has fewer; its answer comes back through this one, streamed or not.
A request that would start at once stays: its conversation may be in this card's prefix cache."""

from __future__ import annotations

import asyncio
import contextlib
import time

import httpx
from freetoken.utils import init_logger

logger = init_logger(__name__, "FrontendAPI")

FROM_PEER = "x-freetoken-peer"  # sent on by another server: answered here, whatever the load
# /v1/responses is left out: a stored response is read back from the server that wrote it
PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages")
_HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "upgrade", "te", "trailer", "proxy-connection"}
_RETRY_S = 10.0  # a server that did not answer is not asked again before


class PeerMiddleware:
    def __init__(self, app, url: str, slots: int, model: str, transport=None) -> None:
        self.app, self.url, self.slots, self.model = app, url.rstrip("/"), slots, model
        self.here = 0  # generation requests this server answers, from their arrival on
        self.there = 0  # sent on and not answered yet
        self.sent = 0
        self._asleep = 0.0
        self._transport = transport
        self._http: httpx.AsyncClient | None = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:  # built on the server's event loop
            self._http = httpx.AsyncClient(
                transport=self._transport, timeout=httpx.Timeout(None, connect=1.0), limits=httpx.Limits(max_connections=None), trust_env=False
            )
        return self._http

    def _sleep(self, why: str) -> None:
        self._asleep = time.monotonic() + _RETRY_S
        logger.warning("--peer %s: %s; not asked again for %.0f s", self.url, why, _RETRY_S)

    async def _has_fewer(self, auth: dict) -> bool:
        if time.monotonic() < self._asleep:
            return False
        try:
            reply = await self._client().get(self.url + "/v1/stats", headers=auth, timeout=1.0)
            reply.raise_for_status()
            stats = reply.json()
            active, model, up = stats["requests"]["active"], stats["model"]["id"], stats["uptime_s"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            self._sleep(f"{type(exc).__name__} {exc}")
            return False
        if model != self.model:
            self._sleep(f"it serves {model!r}, not {self.model!r}")
            return False
        # what was just sent may not be counted there yet
        return up > 0 and max(active, self.there) < self.here

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"].rstrip("/") not in PATHS:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if self.here >= self.slots and FROM_PEER not in headers:
            auth = {k: headers[k] for k in ("authorization", "x-api-key") if k in headers}
            if await self._has_fewer(auth):
                self.there += 1  # at once: the next requests are compared with it while this one's body arrives
                try:
                    body = await _read(receive)
                    if body is None:
                        return
                    if await self._relay(scope, body, receive, send):
                        self.sent += 1
                        return
                finally:
                    self.there -= 1
                receive = _replay(body, receive)
        self.here += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.here -= 1

    async def _relay(self, scope, body: bytes, receive, send) -> bool:
        """The other server's answer; False when it gave none, with nothing sent to the client: this server takes the request."""
        started = False

        async def copy() -> bool:
            nonlocal started
            query = scope.get("query_string", b"").decode("latin-1")
            drop = _HOP | {"accept-encoding"}
            # the bytes as they came: httpx takes a str for ASCII
            out = [(k, v) for k, v in scope["headers"] if k.decode("latin-1").lower() not in drop] + [(FROM_PEER.encode(), b"1")]
            url = self.url + scope["path"] + ("?" + query if query else "")
            async with self._client().stream("POST", url, headers=out, content=body) as reply:
                if reply.status_code == 503:  # loading, or rebuilding its cache
                    self._sleep("it answers 503")
                    return False
                kept = [(k, v) for k, v in reply.headers.raw if k.decode("latin-1").lower() not in _HOP - {"content-length"}]
                started = True
                await send({"type": "http.response.start", "status": reply.status_code, "headers": kept})
                async for chunk in reply.aiter_raw():
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            return True

        work, gone = asyncio.ensure_future(copy()), asyncio.ensure_future(_left(receive))
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():  # the client left: closing the connection makes the other server drop the request
                return True
            return work.result()
        except httpx.HTTPError as exc:
            if started:
                raise
            self._sleep(f"{type(exc).__name__} {exc}")
            return False
        finally:
            for task in (work, gone):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


async def _read(receive) -> bytes | None:
    """The whole body; None when the client left before its end."""
    parts = []
    while True:
        msg = await receive()
        if msg["type"] == "http.disconnect":
            return None
        parts.append(msg.get("body", b""))
        if not msg.get("more_body"):
            return b"".join(parts)


def _replay(body: bytes, receive):
    """``receive`` for a reader that has not seen the body yet."""
    sent = False

    async def again():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return again


async def _left(receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
