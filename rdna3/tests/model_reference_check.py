"""CPU reference parity check for Mistral 5 Nano (N2.6).

Compares the dumped GPU full-model hidden/logits (``rdna3/tests/model_check.py``
``MODEL_CHECK_DUMP``) against the CPU reference model on the same prompt tokens,
loading only the routed experts selected per block. Run on CPU (the ROCm image,
checkpoint mounted at /models/m, dump file mounted at /work)::

    python /src/rdna3/tests/model_reference_check.py
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DUMP = os.environ.get("MODEL_REFERENCE_DUMP", "/work/model-check/gpu-parity.pt")
# GPU and CPU reference use stored BF16 dense weights, BF16 KV and the FP8 indexer.
DENSE_MXFP8 = os.environ.get("MODEL_CHECK_DENSE_MXFP8", "0") == "1"
KV_FP8 = os.environ.get("MODEL_CHECK_KV_FP8", "0") == "1"
INDEXER_FP8 = os.environ.get("MODEL_CHECK_INDEXER_FP8", "1") == "1"


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args, parse_config
    from freetoken.models.mistral5_nano import reference as ref
    from freetoken.models.mistral5_nano import reference_model as ref_model
    from freetoken.models.mistral5_nano.weight import iter_weights
    from freetoken.utils import cached_load_hf_config

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    dump = torch.load(DUMP, map_location="cpu", weights_only=False)
    input_ids = torch.tensor(dump["input_ids"], dtype=torch.long)
    gpu_hidden = dump["hidden"].float()
    gpu_logits = dump["logits"].float()
    print(f"GPU dump: ids={dump['input_ids']} hidden={tuple(gpu_hidden.shape)} logits={tuple(gpu_logits.shape)}", flush=True)

    hf = cached_load_hf_config(MODEL)
    mc = parse_config(hf)
    args = mc.mistral5_args

    t0 = time.perf_counter()
    state = {}
    for name, tensor in iter_weights(MODEL, torch.device("cpu"), include_moe_experts=False, include_non_moe=True):
        key = name
        if name.startswith("model.layers."):
            parts = name.split(".")
            block = int(parts[2])
            if args.layer_specs[block].is_sdsa and ".self_attn.o_proj." in name:
                key = name.replace(".self_attn.o_proj.", ".self_attn.wo.", 1)
        state[key] = tensor
    print(f"dense state loaded: {len(state)} tensors in {time.perf_counter() - t0:.1f}s "
          f"({sum(t.numel() * t.element_size() for t in state.values()) / 2**30:.2f} GiB)", flush=True)

    reader = ShardReader(MODEL, torch.device("cpu"))
    t1 = time.perf_counter()
    streams = ref.embed_three_streams(input_ids, state["model.embed_tokens.weight"], 3)
    eps = args.rms_norm_eps
    loaded_experts = 0
    for block in range(args.num_layers):
        spec = args.layer_specs[block]
        bank = {}
        if spec.is_moe:
            p = f"model.layers.{block}"
            routed_normed = ref.wide_residual_read(
                streams, state[f"{p}.mlp.shortcut_wide_residual.read_logit"],
                state[f"{p}.mlp.shortcut_norm.weight"], eps,
            )
            logits_gate = F.linear(routed_normed.float(), state[f"{p}.mlp.gate.weight"].float())
            _, ids = ref.router_topk(
                logits_gate, state[f"{p}.mlp.router_biases"],
                topk=args.num_experts_per_tok, routed_scale=args.routed_scaling_factor,
                bias_space=args.router_bias_space,
            )
            needed = sorted(set(int(x) for x in ids.reshape(-1).tolist()))
            prefix = spec.mixer_sublayer
            for e in needed:
                base = f"layers.{prefix}.experts.{e}"
                bank[e] = (
                    reader.get_tensor(f"{base}.w1.weight"),
                    reader.get_tensor(f"{base}.w1.weight_scale"),
                    reader.get_tensor(f"{base}.w2.weight"),
                    reader.get_tensor(f"{base}.w2.weight_scale"),
                )
            loaded_experts += len(bank)
        streams, _ = ref_model.forward_block(
            streams, block, state, args,
            expert_banks={block: bank} if bank else {},
            dense_mxfp8=DENSE_MXFP8, kv_fp8=KV_FP8, indexer_fp8=INDEXER_FP8,
        )
        if block % 5 == 0 or block == args.num_layers - 1:
            print(f"block {block + 1}/{args.num_layers} ({time.perf_counter() - t1:.1f}s, experts loaded {loaded_experts})",
                  flush=True)
    reader.close()
    hidden = ref.wide_residual_readout(
        streams, state["model.wide_residual_readout.read_logit"], state["model.norm.weight"], eps,
    )
    logits = ref.lm_head_logits_fp32(hidden, state["lm_head.weight"])
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    print(f"reference forward done in {time.perf_counter() - t1:.1f}s", flush=True)

    def metrics(name, ours, want):
        a, b = ours.float(), want.float()
        diff = (a - b).abs()
        max_abs = diff.max().item()
        ref_rms = b.pow(2).mean().sqrt().item() + 1e-12
        rms_rel = diff.pow(2).mean().sqrt().item() / ref_rms
        rel_max = max_abs / (b.abs().max().item() + 1e-12)
        print(f"{name}: max_abs={max_abs:.4g} rel_max={rel_max:.4g} rms_rel={rms_rel:.4g} "
              f"(ours/{name} std {a.std().item():.4g} ref std {b.std().item():.4g})", flush=True)
        return max_abs, rel_max, rms_rel

    hm = metrics("hidden", gpu_hidden, hidden)
    lm = metrics("logits", gpu_logits, logits)
    top1_gpu = gpu_logits.argmax(-1)
    top1_ref = logits.argmax(-1)
    top5_gpu = gpu_logits.topk(5, dim=-1).indices
    top5_ref = logits.topk(5, dim=-1).indices
    top1_match = torch.equal(top1_gpu, top1_ref)
    top5_overlap = [len(set(a.tolist()) & set(b.tolist())) for a, b in zip(top5_gpu, top5_ref)]
    print(f"top1 gpu={top1_gpu.tolist()} ref={top1_ref.tolist()} match={top1_match} top5_overlap={top5_overlap}", flush=True)
    finite = torch.isfinite(gpu_logits).all() and torch.isfinite(logits).all()
    ok = bool(finite and top1_match and hm[2] < 0.05 and lm[2] < 0.05)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
