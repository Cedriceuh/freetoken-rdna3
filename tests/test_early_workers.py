"""The worker processes started before the server's own imports (freetoken/early_workers.py)."""

from __future__ import annotations

import os
import sys
import time

import pytest

from freetoken import early_workers
from freetoken.early_workers import EarlyWorkers


def _report(ack_queue, value) -> None:
    ack_queue.put((value, os.environ.get("EW_LATER"), os.environ.get("EW_GONE"), "wave" in sys.modules))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FREETOKEN_EARLY_WORKERS", raising=False)


def test_each_runs_its_job_with_the_environment_of_the_moment(monkeypatch):
    monkeypatch.setenv("EW_GONE", "1")
    workers = EarlyWorkers([("wave",), ("wave",)])
    monkeypatch.delenv("EW_GONE")
    monkeypatch.setenv("EW_LATER", "set since")
    processes = workers.take([("one", _report, {"value": 1}), ("two", _report, {"value": 2})])
    assert [p.name for p in processes] == ["one", "two"]
    assert sorted(workers.ack_queue.get(timeout=30) for _ in processes) == [(i, "set since", None, True) for i in (1, 2)]
    for p in processes:
        p.join(30)
        assert p.exitcode == 0
    workers.drop()  # nothing left to end


def test_other_workers_than_expected_are_started_anew():
    workers = EarlyWorkers([("wave",)])
    process = workers._waiting[0][0]
    assert workers.take([("one", _report, {"value": 1}), ("two", _report, {"value": 2})]) is None
    assert not process.is_alive()


def test_a_dead_one_ends_the_others():
    workers = EarlyWorkers([("wave",), ("no_such_module_here",)])
    processes = [p for p, _ in workers._waiting]
    processes[1].join(30)
    assert workers.take([("one", _report, {"value": 1}), ("two", _report, {"value": 2})]) is None
    assert not processes[0].is_alive()


def test_they_end_with_the_server():
    workers = EarlyWorkers([("wave",)])
    process, pipe = workers._waiting.pop()
    pipe.close()  # what the end of the server does
    process.join(30)
    assert process.exitcode == 0


@pytest.mark.parametrize("argv, ranks, tokenizers", [
    (["--model", "m"], 1, 1), (["--tp-size", "2"], 2, 1), (["--tensor-parallel-size=2", "--num-tokenizer", "3"], 2, 4),
    (["--tp-size"], 1, 1), (["--tp-size", "2", "--help"], 0, 0), (["--shell-mode"], 0, 0),
])
def test_the_arguments_say_how_many(monkeypatch, argv, ranks, tokenizers):
    monkeypatch.setattr(early_workers, "EarlyWorkers", lambda roles: roles)
    roles = early_workers.start(argv) or []
    assert (roles.count(early_workers._RANK), roles.count(early_workers._TOKENIZER)) == (ranks, tokenizers)


def test_switched_off(monkeypatch):
    monkeypatch.setenv("FREETOKEN_EARLY_WORKERS", "0")
    assert early_workers.start(["--model", "m"]) is None


def test_every_name_it_imports_exists():
    import importlib.util

    for name in {*early_workers._RANK, *early_workers._TOKENIZER}:
        assert importlib.util.find_spec(name) is not None


def test_the_jobs_name_what_the_functions_take(tmp_path):
    import inspect

    from freetoken.server import launch
    from freetoken.server.args import parse_args
    from freetoken.tokenizer import tokenize_worker

    (tmp_path / "config.json").write_text('{"model_type": "llama", "torch_dtype": "bfloat16"}')
    args, _ = parse_args(["--model", str(tmp_path), "--tp-size", "2", "--num-tokenizer", "1"])
    jobs = launch._worker_jobs(args)
    assert [name for name, _, _ in jobs] == ["freetoken-TP0-scheduler", "freetoken-TP1-scheduler", "freetoken-detokenizer-0", "freetoken-tokenizer-0"]
    assert [kwargs["args"].tp_info.rank for _, _, kwargs in jobs[:2]] == [0, 1]
    for _, run, kwargs in jobs[:2]:
        inspect.signature(run).bind(**kwargs, ack_queue=None)
    for _, _, kwargs in jobs[2:]:
        inspect.signature(tokenize_worker).bind(**{k: v for k, v in kwargs.items() if k != "detach"}, ack_queue=None)
