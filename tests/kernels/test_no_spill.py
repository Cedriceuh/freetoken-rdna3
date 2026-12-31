"""FREETOKEN_NO_SPILL: the Qwen path's Triton kernels need no scratch memory on RDNA3 (compiled for gfx1100 without a GPU),
and give the bits of their usual launches (GPU)."""

import os
import re
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(getattr(torch.version, "hip", None) is None, reason="needs Triton's AMD backend")

# a driver that only compiles: each launch prints the kernel's name and its scratch bytes a lane
OFFLINE = '''
import re, types
import torch
from triton.backends.amd.driver import HIPDriver
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import CompiledKernel
from triton.runtime import driver


class Compiler(HIPDriver):
    def __init__(self): self.utils = self.launcher_cls = None
    def get_current_device(self): return 0
    def set_current_device(self, device): pass
    def get_current_stream(self, device): return 0
    def get_current_target(self): return GPUTarget("hip", "gfx1100", 32)


def launch(kernel, *args, **kwargs):
    print("KERNEL", kernel.name, re.search(r"private_segment_fixed_size: +(\\d+)", kernel.asm["amdgcn"])[1], flush=True)


driver.set_active(Compiler())
CompiledKernel.run = property(lambda self: lambda *a, **k: launch(self))
CompiledKernel.launch_metadata = lambda self, *a: None
torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(shared_memory_per_block=65536)
bank = torch.empty(5 << 30, dtype=torch.uint8)  # never written: above 2 GiB Triton addresses a buffer another way
i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)
'''

ATTENTION = '''
from freetoken.kernel.triton.qsa import attend as A

for rows, heads, kv, decode, host, cached in ((1, 8, 1, True, False, False), (3, 16, 2, True, False, False), (1, 8, 1, True, True, True),
                                              (12, 8, 1, True, True, False), (12, 16, 2, False, False, False), (48, 16, 2, False, False, False),
                                              (300, 8, 1, False, True, False), (600, 16, 2, False, False, False)):
    q = torch.zeros(rows, heads, 256, dtype=torch.bfloat16)
    for k in (torch.zeros(64, 64, kv, 256, dtype=torch.bfloat16), bank[:64 * 64 * kv * 512].view(torch.bfloat16).view(64, 64, kv, 256)):
        more = {}
        if cached:
            row = torch.zeros(4096, kv * 256, dtype=torch.bfloat16)
            more = dict(dcache=A.DecodeCache(row, row.clone(), torch.zeros(4096, dtype=torch.int64), i32(1, 4096), i32(1, 4096),
                                             i32(1), i32(1), i32(2), i32(1), i32(1)))
        A.qsa_sparse_paged_attention(q, k, k, i32(rows, 2048), i32(1, 64), i32(rows), decode=decode, kv_host=host,
                                     gate=torch.zeros_like(q), **more)
'''

PROMPT = '''
from freetoken.kernel.fla import chunk_fwd as F, wy_fast as W
from freetoken.kernel import nvfp4_moe as M
from freetoken.kernel.triton import exl3
from freetoken.moe import fused_nvfp4 as E

B, T, H, K = 1, 2048, 16, 128
x = torch.zeros(B, T, H, K, dtype=torch.bfloat16)
gate, beta, A = torch.zeros(B, T, H), torch.zeros(B, T, H, dtype=x.dtype), torch.zeros(B, T, H, 64, dtype=x.dtype)
common = dict(cu_seqlens=i32(2), chunk_indices=i32(T // 64, 2), T=T, H=H, Hg=H, K=K, BT=64, IS_VARLEN=True)
tuned = F.chunk_gated_delta_rule_fwd_kkt_solve_kernel.fn
for config in tuned.configs:
    tuned.fn[(1, H)](k=x, g=gate, beta=beta, A=A, BC=16, USE_G=True, num_warps=config.num_warps, num_stages=config.num_stages,
                     **config.kwargs, **common)
W.recompute_w_u_fwd(k=x, v=x, beta=beta, A=A, g_cumsum=gate, cu_seqlens=i32(2), chunk_indices=i32(T // 64, 2))

M._gluon_prefill = lambda device: None
for cfg in (E._TUNED_BIG_GATE_UP, E._TUNED_FEW_FULL, E._TUNED_MID, E._TUNED_SHORT_DOWN, E._TUNED_FEW_GATE_UP, E._TAIL_DOWN):
    for n, k, top_k, routed in ((1024, 2048, 8, False), (2048, 512, 1, True), (448, 2048, 8, False), (2048, 288, 1, True)):
        packed, scale = bank[:4096 * n * k // 2].view(4096, n, k // 2), bank[:4096 * n * k // 16].view(4096, n, k // 16)
        M.prefill_gemm(torch.zeros(2048 * 8 // top_k, k, dtype=torch.bfloat16), packed, scale, torch.zeros(4096, n),
                       torch.zeros(2048, 8, n, dtype=torch.bfloat16), torch.zeros(16384), i32(16384),
                       i32(16384 // cfg["BLOCK_SIZE_M"]), i32(1), 16384, top_k, routed, cfg)
exl3.exl3_mid(torch.zeros(4, 1024, 1024), i32(1024), torch.zeros(64, 1024), torch.zeros(64, 512), dtype=torch.float16)
'''

# FREETOKEN_GDN_PROMPT, FREETOKEN_HC_BLOCK
FRONT = '''
from freetoken.kernel.triton import gdn_prompt as P, hc as C

for hk, hv in ((9, 18), (7, 14), (16, 32), (12, 36)):
    x = torch.zeros(700, (2 * hk + hv) * 128, dtype=torch.bfloat16)
    P.conv_qkv(x, x[:, :4].new_zeros(x.shape[1], 4), x.new_zeros(3, x.shape[1], 3), torch.zeros(3, dtype=torch.int64), i32(2), i32(2).bool(), 700,
               hk, hv, 128)
    P.gates(x[:, :hv], x[:, hv:2 * hv], torch.zeros(hv), torch.zeros(hv), torch.zeros(3, dtype=torch.int64), i32(11, 2))
for hidden in (2048, 2560):
    r = torch.zeros(2048, 4 * hidden, dtype=torch.bfloat16)
    y, s, w = r[:, :hidden], torch.zeros(2048, 4, dtype=r.dtype), torch.zeros(4 * hidden, dtype=r.dtype)
    C.hc_combine_rmsnorm(r, y, s, w, 1e-6, 4, inplace=True), C.grouped_gemma_rmsnorm(r, w, 1e-6, 4)
    C.hc_silu(r[:, :256], 4), C.hc_gate_mix(r, r, 4), C.hc_gate_mix(r[:8], r[:8], 4)
'''

DECODE = '''
import types
from freetoken.kernel.triton import spec_sampling as S
from freetoken.kernel.triton.ensure_copy import ensure_copy
from freetoken.moe.offload_kernels import ensure_experts

i64 = lambda *s: torch.zeros(*s, dtype=torch.int64)
for rows in (2, 4, 6, 8):
    for reqs in (1, 4):
        for k in (1, 20, 40):
            one = torch.ones(reqs)
            for q in (None, (i64(reqs, rows - 1, k), torch.zeros(reqs, rows - 1, k))):
                S.spec_sample_from_candidates(torch.zeros(reqs, rows, k), i64(reqs, rows, k), i64(reqs, rows - 1), one, i64(reqs), one,
                                              250000, q=q)
            S.draft_from_candidates(torch.zeros(reqs, k), i64(reqs, k), one, i64(reqs), one, 250000)
for routes in (8, 48, 192, 256):
    for slots in (6000, 10240, 16384):
        for usage in (torch.int32, torch.int64):
            used, step = torch.zeros(slots, dtype=usage), torch.zeros(1, dtype=usage)
            ensure_copy(i32(routes), i32(65536), i32(slots), used, step, i32(routes), i32(routes), i64(1), 0, (i64(2), i64(2), i64(2)), i32(2))
            cache = types.SimpleNamespace(pool_state=lambda layer: (i32(slots), used), slot_for_id=i32(65536), step=step, num_experts=256,
                                          src_indices=i32(routes), evict_slots=i32(routes), num_indices=i64(1), collect_stats=False)
            ensure_experts(cache, 0, i32(routes))
'''


@pytest.mark.parametrize("code, kernels", [(ATTENTION, 3), (PROMPT, 4), (DECODE, 4), (FRONT, 6)],
                         ids=["attention", "prompt", "decode", "front"])
def test_kernels_need_no_scratch_memory(tmp_path, code, kernels):
    env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path), "FREETOKEN_NO_SPILL": "1", "FREETOKEN_NVFP4_PREFILL_TUNED": "1",
           "FREETOKEN_TRITON_FAST_LAUNCH": "0"}
    out = subprocess.run([sys.executable, "-c", OFFLINE + code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    scratch = re.findall(r"KERNEL (\w+) (\d+)", out.stdout)
    assert len({name for name, _ in scratch}) >= kernels, scratch
    assert not {s for s in scratch if s[1] != "0"}


@pytest.mark.parametrize("module, kernels, build", [("sdsa_score", 10, "_module"), ("qsa_prefill", 3, "_module"), ("qsa_step", 2, "_module"),
                                                    ("gdn_step", 2, "_module"), ("moe_front", 2, "_module"),
                                                    ("nvfp4_grouped", 2, "_module"), ("host_allreduce", 1, "_chain"),
                                                    ("gdn_delta", 3, "_module"), ("prompt_attention", 2, "_module"), ("packed_gemm", 3, "_module"),
                                                    ("vit_packed", 2, "_module"), ("hc_prompt", 1, "_module"), ("nvfp4_prompt", 7, "_module"), ("prompt_plan", 2, "_module")])
def test_native_kernels_need_no_scratch_memory(tmp_path, monkeypatch, module, kernels, build):
    """Mistral's indexer scores, Qwen4's attention and fused decode kernels, decider-4b's prompt and tower kernels, built for gfx1100
    without a GPU."""
    import importlib

    from freetoken.kernel import utils

    bin_dir = next((home / "lib/llvm/bin" for home in utils._rocm_homes() if (home / "lib/llvm/bin/llvm-readelf").exists()), None)
    if bin_dir is None:
        pytest.skip("needs ROCm's LLVM tools")
    monkeypatch.setattr(utils, "_load_prebuilt", lambda name: None)
    monkeypatch.setattr(utils, "_rocm_arch_list", lambda: ["gfx1100"])
    wrapper = importlib.import_module(f"freetoken.kernel.{module}")
    monkeypatch.setattr(wrapper, "load_jit", lambda *a, **k: utils.load_jit(*a, **k, build_directory=str(tmp_path)))
    getattr(wrapper, build).__wrapped__()
    (built,) = tmp_path.rglob("*.so")
    run = lambda tool, *args: subprocess.run([bin_dir / tool, *args], check=True, capture_output=True, text=True).stdout
    run("llvm-objcopy", "--dump-section", f".hip_fatbin={tmp_path / 'fat'}", str(built), os.devnull)
    fat = (tmp_path / "fat").read_bytes()
    (tmp_path / "bundle").write_bytes(fat[re.search(rb"CCOB|__CLANG_OFFLOAD_BUNDLE__", fat).start():])
    bundle = ["--type=o", f"--input={tmp_path / 'bundle'}"]
    (target,) = [t for t in run("clang-offload-bundler", "--list", *bundle).split() if "gfx1100" in t]
    run("clang-offload-bundler", "--unbundle", *bundle, f"--targets={target}", f"--output={tmp_path / 'gpu.elf'}")
    scratch = re.findall(r"\.private_segment_fixed_size: +(\d+)", run("llvm-readelf", "--notes", str(tmp_path / "gpu.elf")))
    assert len(scratch) >= kernels and set(scratch) == {"0"}, scratch


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _twice(monkeypatch, module, run, name="NO_SPILL"):
    outs = []
    for on in (False, True):
        monkeypatch.setattr(module, name, on)
        outs.append(run())
    return outs


@gpu
@pytest.mark.parametrize("rows, decode, host", [(1, True, False), (4, True, True), (48, False, False), (300, False, False), (2048, False, False)])
def test_attention_gives_the_same_answer(monkeypatch, rows, decode, host):
    from freetoken.kernel.triton.qsa import attend

    ctx, page, heads, topk = 16384, 64, 16, 2048
    g = torch.Generator(device="cuda").manual_seed(rows)
    rand = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16, generator=g)
    q, k, v = rand(rows, heads, 256), rand(ctx // page, page, 2, 256), rand(ctx // page, page, 2, 256)
    picked = torch.sort(torch.randint(0, ctx, (rows, topk), device="cuda", generator=g), dim=1).values
    seen = torch.randint(1, topk + 1, (rows, 1), device="cuda", generator=g)
    picked = torch.where(torch.arange(topk, device="cuda")[None] < seen, picked, -1).to(torch.int32).contiguous()
    table = torch.arange(ctx // page, device="cuda", dtype=torch.int32)[None].contiguous()
    requests = torch.zeros(rows, device="cuda", dtype=torch.int32)
    a, b = _twice(monkeypatch, attend.spill, lambda: attend.qsa_sparse_paged_attention(
        q, k, v, picked, table, requests, decode=decode, kv_host=host).clone(), "ENABLED")
    if decode:  # the merge of 64 splits adds them in another order over 4 warps: a few last bits in 100,000 values
        assert (a != b).float().mean() < 5e-4 and torch.allclose(a.float(), b.float(), rtol=0.05, atol=1e-3)
    else:
        assert torch.equal(a, b)


@gpu
def test_recompute_w_u_gives_the_same_bits(monkeypatch):
    from freetoken.kernel.fla import wy_fast

    B, T, H, K = 1, 2048, 16, 128
    g = torch.Generator(device="cuda").manual_seed(1)
    rand = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16, generator=g)
    k, v, beta, A = rand(B, T, H, K), rand(B, T, H, K), rand(B, T, H), torch.tril(rand(B, T, H, 64).view(-1, H, 64, 64)).view(B, T, H, 64)
    gate = -torch.rand(B, T, H, device="cuda", generator=g)
    a, b = _twice(monkeypatch, wy_fast, lambda: wy_fast.recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=gate, cu_seqlens=None))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@gpu
@pytest.mark.parametrize("rows, k", [(4, 20), (6, 20), (8, 20), (4, 40), (6, 40)])
def test_sampling_gives_the_same_draws(monkeypatch, rows, k):
    from freetoken.kernel.triton import spec_sampling

    g = torch.Generator(device="cuda").manual_seed(k)
    reqs, vocab = 64, 200
    ids = torch.stack([torch.randperm(vocab, device="cuda", generator=g)[:k] for _ in range(reqs * rows)]).view(reqs, rows, k)
    vals = torch.sort(torch.randn(reqs, rows, k, device="cuda", generator=g) * 3, dim=-1, descending=True).values
    q = (ids[:, :-1].flip(-1).contiguous(), torch.softmax(torch.randn(reqs, rows - 1, k, device="cuda", generator=g), -1))
    drafts, ones = q[0][:, :, 0].contiguous(), torch.ones(reqs, device="cuda")

    def run():
        return spec_sampling.spec_sample_from_candidates(vals, ids, drafts, ones * 0.6, torch.full((reqs,), k, device="cuda"), ones * 0.95,
                                                         vocab, q=q, gen=torch.Generator(device="cuda").manual_seed(7))

    (tokens, n), (tokens2, n2) = _twice(monkeypatch, spec_sampling, run)
    assert torch.equal(n, n2) and torch.equal(tokens, tokens2)


@gpu
def test_exl3_mid_gives_the_same_bits(monkeypatch):
    from freetoken.kernel.triton import exl3

    g = torch.Generator(device="cuda").manual_seed(3)
    c, signs = torch.randn(4, 1024, 1024, device="cuda", generator=g), lambda *s: torch.randn(*s, device="cuda", generator=g)
    slots, svh, suh = torch.randint(0, 64, (1024,), device="cuda", dtype=torch.int32, generator=g), signs(64, 1024), signs(64, 512)
    a, b = _twice(monkeypatch, exl3, lambda: exl3.exl3_mid(c, slots, svh, suh, dtype=torch.float16))
    assert torch.equal(a, b)
