"""GPU check: Mistral 5 Nano non-gated MXFP4 expert kernels on real weights.

Loads real routed experts (0 and 1 of block 3 / checkpoint prefix ``layers.5``) and
compares the decode GEMV chain and grouped prefill GEMM chain against the CPU dequant
reference (``reference._moe_expert_from_dequant``), then checks the TP=2 intermediate
slicing (w1 rows 2048, w2 packed bytes/scales) and row-parallel all-reduce path.
Run in the ROCm image with the checkpoint mounted at /models/m.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("MXFP4_CHECK_DEVICE", "cuda")

LATENT, INNER, CLAMP = 768, 4096, 16.0
T, TOPK = 4, 2


def _metrics(ours: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    a, b = ours.float(), ref.float()
    diff = (a - b).abs()
    max_abs = diff.max().item()
    rel = (diff.max().item() / (b.abs().max().item() + 1e-8)) if diff.numel() else 0.0
    rms = (diff.pow(2).mean().sqrt() / (b.pow(2).mean().sqrt() + 1e-8)).item() if diff.numel() else 0.0
    return max_abs, rel, rms


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import reference as ref
    from freetoken.moe.fused_mistral_fp4 import (
        routed_experts_mistral_fp4,
        routed_experts_mistral_fp4_prefill,
        slice_mistral_expert_banks_tp,
    )

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    device = torch.device(DEVICE)
    torch.manual_seed(20261218)

    raw: dict[str, torch.Tensor] = {}
    reader = ShardReader(MODEL, torch.device("cpu"))
    try:
        for e in range(2):
            for proj in ("w1", "w2"):
                for kind in ("weight", "weight_scale"):
                    name = f"layers.5.experts.{e}.{proj}.{kind}"
                    raw[(e, proj, kind)] = reader.get_tensor(name)
    finally:
        reader.close()

    def stack(proj, kind):
        return torch.stack([raw[(e, proj, kind)] for e in range(2)]).contiguous()

    banks_cpu = (stack("w1", "weight"), stack("w1", "weight_scale"),
                 stack("w2", "weight"), stack("w2", "weight_scale"))
    banks = tuple(t.to(device) for t in banks_cpu)
    g = torch.Generator(device="cpu").manual_seed(7)
    x_cpu = (torch.randn(T, LATENT, generator=g) * 0.2).to(torch.bfloat16)
    x = x_cpu.to(device)
    slots = torch.stack([torch.randperm(2, generator=g)[:TOPK] for _ in range(T)])
    slots = slots.to(device=device, dtype=torch.int32).contiguous()
    weights = (torch.rand(T, TOPK, generator=g) * 1.5).to(device=device, dtype=torch.float32).contiguous()

    # CPU dequant reference
    W1 = ref.dequantize_mxfp4_e8m0(banks_cpu[0], banks_cpu[1])
    W2 = ref.dequantize_mxfp4_e8m0(banks_cpu[2], banks_cpu[3])
    slots_c, w_c = slots.cpu(), weights.cpu()
    want = torch.zeros(T, LATENT, dtype=torch.float32)
    for t in range(T):
        for r in range(TOPK):
            e = int(slots_c[t, r])
            y = ref._moe_expert_from_dequant(
                x_cpu[t:t + 1], W1[e], W2[e], clamp_scale=CLAMP, act_quant=True
            )
            want[t] += w_c[t, r].float() * y[0].float()
    want = want.to(torch.bfloat16)

    out_dec = routed_experts_mistral_fp4(x, slots, weights, *banks, clamp_scale=CLAMP).cpu()
    out_pre = routed_experts_mistral_fp4_prefill(
        x, slots, weights, *banks, clamp_scale=CLAMP, num_rows=2
    ).cpu()
    torch.cuda.synchronize()
    dec_m = _metrics(out_dec, want)
    pre_m = _metrics(out_pre, want)
    repeat = torch.equal(
        routed_experts_mistral_fp4(x, slots, weights, *banks, clamp_scale=CLAMP).cpu(), out_dec
    )
    print(
        f"decode: max_abs={dec_m[0]:.4g} rel={dec_m[1]:.4g} rms_rel={dec_m[2]:.4g} | "
        f"prefill: max_abs={pre_m[0]:.4g} rel={pre_m[1]:.4g} rms_rel={pre_m[2]:.4g} | "
        f"deterministic={repeat}",
        flush=True,
    )

    # TP=2 intermediate slicing: rank partials sum (row-parallel all-reduce) to full.
    s0 = slice_mistral_expert_banks_tp(*banks, rank=0, world_size=2)
    s1 = slice_mistral_expert_banks_tp(*banks, rank=1, world_size=2)
    p0 = routed_experts_mistral_fp4(x, slots, weights, *s0, clamp_scale=CLAMP)
    p1 = routed_experts_mistral_fp4(x, slots, weights, *s1, clamp_scale=CLAMP)

    class _AddPeer:
        def __init__(self, peer):
            self.peer = peer

        def all_reduce(self, x):
            return x + self.peer

    tp_dec = routed_experts_mistral_fp4(
        x, slots, weights, *s0, clamp_scale=CLAMP, comm=_AddPeer(p1)
    ).cpu()
    tp_pre = routed_experts_mistral_fp4_prefill(
        x, slots, weights, *s0, clamp_scale=CLAMP, num_rows=2, comm=_AddPeer(
            routed_experts_mistral_fp4_prefill(
                x, slots, weights, *s1, clamp_scale=CLAMP, num_rows=2
            )
        )
    ).cpu()
    td = _metrics(tp_dec, out_dec)
    tp = _metrics(tp_pre, out_pre)
    print(
        f"TP=2 slice shapes: w1={tuple(s0[0].shape)} w1s={tuple(s0[1].shape)} "
        f"w2={tuple(s0[2].shape)} w2s={tuple(s0[3].shape)}",
        flush=True,
    )
    print(
        f"TP=2 vs full: decode max_abs={td[0]:.4g} rel={td[1]:.4g} rms_rel={td[2]:.4g} | "
        f"prefill max_abs={tp[0]:.4g} rel={tp[1]:.4g} rms_rel={tp[2]:.4g}",
        flush=True,
    )
    ok = (
        dec_m[2] < 2e-2 and pre_m[2] < 2e-2
        and td[2] < 2e-2 and tp[2] < 2e-2
        and repeat
        and torch.isfinite(out_dec).all() and torch.isfinite(out_pre).all()
    )
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
