"""--peer: which requests go to the other card's server, and what the client gets of it."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from freetoken.server.peer import FROM_PEER, PeerMiddleware

BODY = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()


class Peer:
    """The other server: what it was asked, and its answers."""

    def __init__(self, active=0, model="m", status=200, chunks=(b"data: 1\n\n", b"data: 2\n\n"), dead=(), uptime=5, hold=None):
        self.active, self.model, self.status, self.chunks, self.dead, self.uptime, self.hold = active, model, status, chunks, dead, uptime, hold
        self.asked, self.closed = [], False

    async def __call__(self, request):
        self.asked.append(request)
        if request.url.path in self.dead:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/v1/stats":
            return httpx.Response(200, json={"requests": {"active": self.active}, "model": {"id": self.model}, "uptime_s": self.uptime})
        return httpx.Response(self.status, headers={"content-type": "text/event-stream"}, stream=self._Body(self))

    class _Body(httpx.AsyncByteStream):
        def __init__(self, peer):
            self.peer = peer

        async def __aiter__(self):
            for c in self.peer.chunks:
                yield c
                if self.peer.hold:
                    await self.peer.hold.wait()

        async def aclose(self):
            self.peer.closed = True

    @property
    def posts(self):
        return [r for r in self.asked if r.method == "POST"]


def _server(peer, slots=1):
    seen = []

    async def app(scope, receive, send):
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body"):
                break
        seen.append(body)
        await app.go.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"here"})

    app.go = asyncio.Event()
    return PeerMiddleware(app, "http://peer", slots, "m", transport=httpx.MockTransport(peer)), app, seen


async def _call(server, path="/v1/chat/completions", headers=(), leave=None, rest=None):
    """(status, body) of one POST whose body arrives in two parts, the second one after ``rest``."""
    parts = [{"type": "http.request", "body": BODY[:9], "more_body": True}, {"type": "http.request", "body": BODY[9:], "more_body": False}]
    out = []

    async def receive():
        if parts:
            if rest and len(parts) == 1:
                await rest.wait()
            return parts.pop(0)
        await (leave or asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        out.append(msg)

    scope = {"type": "http", "method": "POST", "path": path, "query_string": b"", "headers": [(b"content-type", b"application/json"), *headers]}
    await server(scope, receive, send)
    return out[0]["status"] if out else None, b"".join(m.get("body", b"") for m in out[1:])


def _with_one_running(peer, then, slots=1):
    """``then(server, app, seen)`` once this server answers one request."""

    async def go():
        server, app, seen = _server(peer, slots)
        first = asyncio.ensure_future(_call(server))
        while not seen:
            await asyncio.sleep(0)
        try:
            return await asyncio.wait_for(then(server, app, seen), 5)
        finally:
            app.go.set()
            assert await first == (200, b"here")
            assert (server.here, server.there) == (0, 0)

    return asyncio.run(go())


def test_a_request_that_would_wait_goes_to_the_server_with_fewer():
    peer = Peer(active=0)

    async def then(server, app, seen):
        assert await _call(server, headers=[(b"authorization", b"Bearer k")]) == (200, b"data: 1\n\ndata: 2\n\n")
        assert (server.sent, len(seen)) == (1, 1)

    _with_one_running(peer, then)
    (post,) = peer.posts
    assert post.content == BODY and post.headers[FROM_PEER] == "1"
    assert all(r.headers["authorization"] == "Bearer k" for r in peer.asked)


@pytest.mark.parametrize(
    "peer, slots, headers, path",
    [
        (Peer(active=1), 1, (), "/v1/chat/completions"),  # as many there
        (Peer(active=0), 2, (), "/v1/chat/completions"),  # it starts here at once
        (Peer(active=0), 1, [(FROM_PEER.encode(), b"1")], "/v1/chat/completions"),  # sent by the other server
        (Peer(active=0, model="other"), 1, (), "/v1/chat/completions"),
        (Peer(active=0, uptime=0), 1, (), "/v1/chat/completions"),  # still loading
        (Peer(active=0, dead=("/v1/stats",)), 1, (), "/v1/chat/completions"),
        (Peer(active=0, dead=("/v1/chat/completions",)), 1, (), "/v1/chat/completions"),
        (Peer(active=0, status=503), 1, (), "/v1/chat/completions"),
        (Peer(active=0), 1, (), "/v1/responses"),
    ],
)
def test_the_others_are_answered_here_whole(peer, slots, headers, path):
    async def then(server, app, seen):
        second = asyncio.ensure_future(_call(server, path, headers))
        while len(seen) < 2:
            await asyncio.sleep(0)
        app.go.set()
        assert await second == (200, b"here")
        assert seen[1] == BODY and server.sent == 0

    _with_one_running(peer, then, slots)


def test_a_header_goes_on_as_it_came():
    peer = Peer(active=0)
    title = (b"x-title", b"caf" + bytes([0xE9]))

    async def then(server, app, seen):
        assert (await _call(server, headers=[title]))[0] == 200
        assert len(peer.posts) == 1 and title in [(k.lower(), v) for k, v in peer.posts[0].headers.raw]

    _with_one_running(peer, then)


def test_requests_whose_bodies_are_still_coming_do_not_all_leave():
    peer = Peer(active=0)

    async def then(server, app, seen):
        rest = asyncio.Event()
        calls = [asyncio.ensure_future(_call(server, rest=rest)) for _ in range(3)]
        for _ in range(50):
            await asyncio.sleep(0)
        app.go.set()
        rest.set()
        answers = [body for _, body in await asyncio.gather(*calls)]
        assert len(peer.posts) == 2 and answers.count(b"here") == 1  # four in all, two on each

    _with_one_running(peer, then)


def test_a_server_that_does_not_answer_is_left_alone_for_a_while():
    peer = Peer(dead=("/v1/stats",))

    async def then(server, app, seen):
        app.go.set()
        await _call(server)
        server.here += 1
        await _call(server)
        await _call(server)
        server.here -= 1

    _with_one_running(peer, then)
    assert len(peer.asked) == 1


def test_an_error_of_the_other_server_reaches_the_client():
    async def then(server, app, seen):
        assert (await _call(server))[0] == 400

    _with_one_running(Peer(status=400), then)


def test_a_client_that_leaves_closes_the_other_servers_request():
    async def then(server, app, seen):
        leave = asyncio.Event()
        call = asyncio.ensure_future(_call(server, leave=leave))
        while not peer.posts:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        assert not peer.closed
        leave.set()
        await call
        assert peer.closed

    peer = Peer()

    async def held(server, app, seen):
        peer.hold = asyncio.Event()
        await then(server, app, seen)

    _with_one_running(peer, held)
