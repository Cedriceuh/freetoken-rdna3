"""A non-streamed request whose client leaves: the generation is cancelled and the request aborted in the engine."""

import asyncio

import pytest

from freetoken.server.generation import ClientGone, until_client_gone


class _State:
    def __init__(self):
        self.aborted = []

    async def abort_user(self, uid):
        self.aborted.append(uid)


class _Request:
    """After its body, a connection's next message is its disconnect; ``gone_after`` seconds from the first wait."""

    def __init__(self, gone_after: float, message: str = "http.disconnect"):
        self.gone_after, self.message, self.waits, self.cancelled = gone_after, message, 0, 0

    async def receive(self) -> dict:
        self.waits += 1
        try:
            await asyncio.sleep(self.gone_after)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return {"type": self.message}

    async def is_disconnected(self) -> bool:  # what a middleware makes of it
        return False


def test_a_client_that_left_ends_the_generation():
    async def run():
        state, cancelled = _State(), []

        async def generation():
            try:
                await asyncio.sleep(3600)  # the engine reading a long prompt
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        with pytest.raises(ClientGone):
            await until_client_gone(generation(), state, _Request(gone_after=0.02), 7)
        await asyncio.sleep(0)  # the abort is its own task
        return state.aborted, cancelled

    aborted, cancelled = asyncio.run(run())
    assert aborted == [7] and cancelled == [True]


def test_a_client_that_stays_gets_its_reply_and_no_abort():
    async def run():
        state, request = _State(), _Request(gone_after=10**9)

        async def generation():
            await asyncio.sleep(0.05)
            return "reply"

        out = await until_client_gone(generation(), state, request, 7)
        await asyncio.sleep(0)
        return out, state.aborted, request.waits, request.cancelled

    out, aborted, waits, cancelled = asyncio.run(run())
    assert out == "reply" and aborted == [] and (waits, cancelled) == (1, 1)  # the watch ends with the reply


def test_an_error_of_the_generation_passes_through():
    async def run():
        async def generation():
            raise ValueError("bad request")

        with pytest.raises(ValueError):
            await until_client_gone(generation(), _State(), _Request(gone_after=10**9), 7)

    asyncio.run(run())


def test_without_a_connection_to_watch_it_only_awaits():
    async def run():
        async def generation():
            return 3

        return await until_client_gone(generation(), _State(), None, 7), await until_client_gone(generation(), object(), _Request(0), 7)

    assert asyncio.run(run()) == (3, 3)


def test_a_message_that_is_no_disconnect_leaves_the_generation_alone():
    async def run():
        state = _State()

        async def generation():
            await asyncio.sleep(0.05)
            return "reply"

        out = await until_client_gone(generation(), state, _Request(gone_after=0.01, message="http.request"), 7)
        return out, state.aborted

    assert asyncio.run(run()) == ("reply", [])


def test_a_cancelled_handler_aborts_too():
    async def run():
        state = _State()

        async def generation():
            await asyncio.sleep(3600)

        task = asyncio.ensure_future(until_client_gone(generation(), state, _Request(gone_after=10**9), 9))
        await asyncio.sleep(0.03)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        return state.aborted

    assert asyncio.run(run()) == [9]
