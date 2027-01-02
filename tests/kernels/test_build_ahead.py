"""The JIT modules whose sources changed, built together at the next start (kernel/build_ahead.py)."""

import json
import threading

import pytest

from freetoken.kernel import build_ahead, utils


def call(name, file):
    return {"args": [name, "v1"], "cpp_files": [], "cuda_files": [file]}


@pytest.fixture
def start(tmp_path, monkeypatch):
    """start(digests) -> (the thread, the calls built): a server start where ``digests`` gives each file's sources."""
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(utils, "pin_arch", lambda: None)

    def go(digests, build=None):
        built = []
        monkeypatch.setattr(build_ahead, "_path", None)
        monkeypatch.setattr(build_ahead, "_plan", {})
        monkeypatch.setattr(build_ahead, "_early", [])
        monkeypatch.setattr(utils, "jit_sources", lambda c: digests[c["cuda_files"][0]])
        monkeypatch.setattr(utils, "build_jit", build or (lambda c: built.append(c["args"][0])))
        thread = build_ahead.begin("some_model")
        if thread is not None:
            thread.join()
        return thread, sorted(built)

    go.file = tmp_path / "modules" / "some_model.json"
    return go


def ask(**digests):
    for file, digest in digests.items():
        build_ahead.note(f"m_{file}", call(f"m_{file}", file), digest)


def test_only_what_changed_is_built_again(start):
    assert start({}) == (None, [])  # the first start of all: nothing is known
    ask(a="1", b="1", c="1")
    assert start({"a": "1", "b": "1", "c": "1"}) == (None, [])
    ask(a="1", b="1", c="1")
    assert start({"a": "1", "b": "2", "c": "2"})[1] == ["m_b", "m_c"]


def test_a_module_built_but_not_called_since_is_not_built_again(start):
    start({})
    ask(a="1")
    assert start({"a": "2"})[1] == ["m_a"]
    assert start({"a": "2"}) == (None, [])


def test_the_builds_run_together(start):
    start({})
    ask(a="1", b="1")
    both = threading.Barrier(2, timeout=10)  # broken if one build waits for the other
    built = []
    start({"a": "2", "b": "2"}, build=lambda c: (both.wait(), built.append(c["args"][0])))
    assert sorted(built) == ["m_a", "m_b"]


def test_a_module_that_no_longer_builds_or_is_no_longer_called_is_dropped(start):
    start({})
    ask(a="1", b="1")

    def fails(c):
        raise RuntimeError("no member named run")

    start({"a": "2", "b": "1"}, build=fails)
    ask(b="1")
    assert list(json.loads(start.file.read_text())) == ["m_b"]
    for _ in range(build_ahead._FORGET + 1):
        start({"b": "1"})
        ask(d="1")
    assert list(json.loads(start.file.read_text())) == ["m_d"]


def test_modules_called_before_the_model_is_known_are_kept(start, monkeypatch):
    monkeypatch.setattr(build_ahead, "_path", None)
    monkeypatch.setattr(build_ahead, "_early", [])
    ask(a="1")
    monkeypatch.setattr(utils, "jit_sources", lambda c: "1")
    assert build_ahead.begin("some_model") is None
    assert list(json.loads(start.file.read_text())) == ["m_a"]


def test_an_unreadable_list_is_as_none(start):
    start.file.parent.mkdir(parents=True)
    start.file.write_text("[1, 2]")
    assert start({}) == (None, [])
    ask(a="1")
    assert list(json.loads(start.file.read_text())) == ["m_a"]


def test_it_can_be_turned_off(start, monkeypatch):
    monkeypatch.setenv("FREETOKEN_BUILD_AHEAD", "0")
    assert start({}) == (None, [])
    ask(a="1")
    assert not start.file.exists()
