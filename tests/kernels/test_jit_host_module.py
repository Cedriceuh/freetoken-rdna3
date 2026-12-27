"""The prebuilt host module of the JIT kernels: the package's own, else the one FREETOKEN_HOST_MODULE names."""

import importlib.util

import pytest

from freetoken.kernel import jit


@pytest.fixture
def no_host_in_tree(monkeypatch):
    spec = importlib.util.find_spec("freetoken.kernel._host")
    monkeypatch.setattr(jit.importlib.util, "find_spec", lambda name: None)
    jit.host.cache_clear()
    yield spec
    jit.host.cache_clear()


def test_a_tree_without_a_host_module_takes_the_installed_one(no_host_in_tree, monkeypatch):
    if no_host_in_tree is None:
        pytest.skip("no built host module here")
    monkeypatch.setenv(jit.HOST_MODULE_ENV, no_host_in_tree.origin)
    assert callable(jit.host().index_bind)


def test_no_host_module_anywhere_says_what_to_do(no_host_in_tree, monkeypatch):
    monkeypatch.delenv(jit.HOST_MODULE_ENV, raising=False)
    with pytest.raises(RuntimeError, match=jit.HOST_MODULE_ENV):
        jit.host()
