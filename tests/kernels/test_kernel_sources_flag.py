"""The digest that names a compiled kernel module in the cache (kernel/utils.py)."""

import shutil

import pytest

from freetoken.kernel import utils


@pytest.fixture
def sources(tmp_path, monkeypatch):
    shutil.copytree(utils.KERNEL_PATH / "jit", tmp_path / "jit")
    shutil.copytree(utils.KERNEL_PATH / "include", tmp_path / "include")
    monkeypatch.setattr(utils, "KERNEL_PATH", tmp_path)

    def flag(name):
        utils._sources_flag.cache_clear()
        return utils._sources_flag((str(tmp_path / "jit" / name),))

    yield tmp_path, flag
    utils._sources_flag.cache_clear()


def test_a_change_names_again_only_the_modules_that_read_the_file(sources):
    root, flag = sources
    names = ("ordered_copy.cuh", "hc_prompt.cuh", "vit_packed.cuh", "host_allreduce.cuh")
    before = {n: flag(n) for n in names}
    assert len(set(before.values())) == len(names)
    with open(root / "jit" / "wmma.cuh", "a") as f:  # hc_prompt and vit_packed reach it through packed_gemm.cuh
        f.write("// changed\n")
    assert [n for n in names if flag(n) != before[n]] == ["hc_prompt.cuh", "vit_packed.cuh"]


def test_the_same_sources_elsewhere_are_other_modules(sources, tmp_path_factory, monkeypatch):
    # tvm-ffi names a module after their path too: with one digest for both, a list written by a mounted tree told the
    # image that nothing was left to build (kernel/build_ahead.py), and it built one module after the other
    root, flag = sources
    before, other = flag("ordered_copy.cuh"), tmp_path_factory.mktemp("elsewhere") / "csrc"
    shutil.copytree(root, other)
    monkeypatch.setattr(utils, "KERNEL_PATH", other)
    utils._sources_flag.cache_clear()
    assert utils._sources_flag((str(other / "jit" / "ordered_copy.cuh"),)) != before


def test_a_shared_header_names_every_module_again(sources):
    root, flag = sources
    before = flag("ordered_copy.cuh"), flag("hc_prompt.cuh")
    with open(root / "include" / "freetoken" / "utils.cuh", "a") as f:
        f.write("// changed\n")
    assert flag("ordered_copy.cuh") != before[0] and flag("hc_prompt.cuh") != before[1]


def test_an_include_that_is_not_there_counts_every_source(sources):
    root, flag = sources
    with open(root / "jit" / "ordered_copy.cuh", "a") as f:
        f.write('#include "elsewhere.cuh"\n')
    before = flag("ordered_copy.cuh")
    with open(root / "jit" / "sdsa_topk.cuh", "a") as f:
        f.write("// changed\n")
    assert flag("ordered_copy.cuh") != before
