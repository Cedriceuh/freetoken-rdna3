"""A prompt refused for lack of VRAM (FREETOKEN_PREFILL_VRAM_GUARD) is a passing server condition on every API: the
client may send the same request again, the request itself is not at fault."""
from __future__ import annotations

import json

from freetoken.server import anthropic_api, openai_api, responses_api
from freetoken.server.generation import BACKEND_FAILED, INSUFFICIENT_VRAM, GenerationError

MSG = "not enough free VRAM to read a prompt"


def _body(resp):
    return json.loads(resp.body)


def test_chat_completions_answers_503_server_error():
    resp = openai_api._reply_error_response(MSG, INSUFFICIENT_VRAM)
    assert resp.status_code == 503
    assert _body(resp)["error"]["type"] == "server_error" and _body(resp)["error"]["code"] == INSUFFICIENT_VRAM
    assert openai_api._reply_error_response(MSG, BACKEND_FAILED).status_code == 500
    assert openai_api._reply_error_response(MSG, None).status_code == 400


def test_responses_answers_503_whatever_status_the_caller_passed():
    resp = responses_api._error_response(400, MSG, INSUFFICIENT_VRAM)
    assert resp.status_code == 503 and _body(resp)["error"]["type"] == "server_error"
    other = responses_api._error_response(400, "bad", None)
    assert other.status_code == 400 and _body(other)["error"]["type"] == "invalid_request_error"


def test_the_refusal_is_not_a_dead_backend():
    assert not GenerationError(MSG, INSUFFICIENT_VRAM).server_fault
    assert anthropic_api.INSUFFICIENT_VRAM == INSUFFICIENT_VRAM
