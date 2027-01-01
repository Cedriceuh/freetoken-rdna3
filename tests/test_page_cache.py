"""The dense weights asked for before the ranks need them (freetoken/page_cache.py)."""

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from freetoken import page_cache


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(page_cache._RANGES_ENV, raising=False)
    monkeypatch.delenv("FREETOKEN_WARM_DENSE", raising=False)


@pytest.fixture
def model(tmp_path):
    big = lambda: torch.zeros(6 << 20, dtype=torch.uint8)
    save_file({"layers.0.experts.0.w1.weight": big(), "layers.0.norm.weight": torch.ones(8)}, tmp_path / "a.safetensors")
    save_file({"layers.1.experts.0.w1.weight": big(), "mtp_layers.0.experts.0.w1.weight": torch.ones(16),
               "model.ple.ngram_embedding.shard_0.weight": big()}, tmp_path / "b.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}))
    return str(tmp_path)


def test_experts_and_the_ngram_table_are_left_out(model):
    sizes = {os.path.basename(path): end - begin for path, begin, end in page_cache._ranges(model)}
    assert sizes == {"a.safetensors": 32, "b.safetensors": 64}


@pytest.mark.parametrize("argv, starts", [
    (["--model", "{}"], True), (["--port", "1", "--model-path={}"], True), (["--model"], False), ([], False),
    (["--model", "someone/on-the-hub"], False), (["--model", "{}", "--dummy-weight"], False),
])
def test_the_model_is_found_in_the_arguments(model, argv, starts):
    thread = page_cache.warm_dense([a.format(model) for a in argv])
    assert (thread is not None) == starts
    if thread:
        thread.join()
        assert len(json.loads(os.environ[page_cache._RANGES_ENV])["ranges"]) == 2


def test_the_ranks_take_the_ranges_found(model, monkeypatch):
    page_cache.warm_dense(["--model", model]).join()
    monkeypatch.setattr(page_cache, "_ranges", lambda folder: pytest.fail("parsed again"))
    assert page_cache._warm(model) == 96
    page_cache.finish_dense(model)
    page_cache.drop_dense(model)


def test_a_broken_checkpoint_is_left_to_the_loader(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"\x10")
    page_cache.warm_dense(["--model", str(tmp_path)]).join()
    page_cache.finish_dense(str(tmp_path))


def test_off_switch(model, monkeypatch):
    monkeypatch.setenv("FREETOKEN_WARM_DENSE", "0")
    assert page_cache.warm_dense(["--model", model]) is None


def test_needs_no_heavy_import():
    code = "import sys, freetoken.page_cache; sys.exit(any(m in sys.modules for m in ('torch', 'numpy', 'safetensors')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
