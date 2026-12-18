"""N2.8 CPU precision pass: serving precision choices vs the reference vLLM config.

Runs the real-weight CPU reference on a short prompt + continuation sequence for four
switch sets (reference MXFP8 dense + fp8 KV + fp8 indexer; stored BF16 dense; the GPU
serving path's BF16 dense + BF16 KV + fp8 indexer; and all-BF16 indexer), reports
continuation NLL/top-1/greedy path, pairwise logit deltas and the GPU serving dump
comparison. Run on CPU with the ROCm image (OMP_NUM_THREADS=8 avoids the 64-thread
oversubscription under an 8-CPU cgroup):

    python /src/rdna3/tests/model_precision_check.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
GPU_DUMP = os.environ.get("MODEL_PRECISION_GPU_DUMP", "/work/model-check/gpu-seq.pt")
REPORT = os.environ.get("MODEL_PRECISION_REPORT", "/work/model-check/precision-report.json")
PREFIX_TOKENS = int(os.environ.get("MODEL_PRECISION_PREFIX", "5"))


def _metrics(ours, want):
    a, b = ours.float(), want.float()
    diff = (a - b).abs()
    max_abs = diff.max().item()
    rel_max = max_abs / (b.abs().max().item() + 1e-12)
    rms_rel = diff.pow(2).mean().sqrt().item() / (b.pow(2).mean().sqrt().item() + 1e-12)
    return {"max_abs": max_abs, "rel_max": rel_max, "rms_rel": rms_rel}


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import parse_config
    from freetoken.models.mistral5_nano import reference as ref
    from freetoken.models.mistral5_nano import reference_model as ref_model
    from freetoken.models.mistral5_nano.weight import iter_weights
    from freetoken.utils import cached_load_hf_config

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    gpu_dump = torch.load(GPU_DUMP, map_location="cpu", weights_only=False)
    ids = [int(x) for x in gpu_dump["input_ids"]]
    input_ids = torch.tensor(ids, dtype=torch.long)
    gpu_hidden = gpu_dump["hidden"].float()
    gpu_logits = gpu_dump["logits"].float()
    print(f"GPU sequence dump: ids={ids} prefix_tokens={PREFIX_TOKENS} hidden={tuple(gpu_hidden.shape)} "
          f"logits={tuple(gpu_logits.shape)}", flush=True)

    hf = cached_load_hf_config(MODEL)
    mc = parse_config(hf)
    args = mc.mistral5_args

    t0 = time.perf_counter()
    state = {}
    for name, tensor in iter_weights(MODEL, torch.device("cpu"), include_moe_experts=False, include_non_moe=True):
        key = name
        if name.startswith("model.layers."):
            block = int(name.split(".")[2])
            if args.layer_specs[block].is_sdsa and ".self_attn.o_proj." in name:
                key = name.replace(".self_attn.o_proj.", ".self_attn.wo.", 1)
        state[key] = tensor
    print(f"dense state loaded: {len(state)} tensors in {time.perf_counter() - t0:.1f}s", flush=True)
    reader = ShardReader(MODEL, torch.device("cpu"))
    eps = args.rms_norm_eps

    def run_variant(name: str, dense_mxfp8: bool, kv_fp8: bool, indexer_fp8: bool):
        t1 = time.perf_counter()
        streams = ref.embed_three_streams(input_ids, state["model.embed_tokens.weight"], 3)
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
                _, route_ids = ref.router_topk(
                    logits_gate, state[f"{p}.mlp.router_biases"],
                    topk=args.num_experts_per_tok, routed_scale=args.routed_scaling_factor,
                    bias_space=args.router_bias_space,
                )
                needed = sorted(set(int(x) for x in route_ids.reshape(-1).tolist()))
                prefix = spec.mixer_sublayer
                for e in needed:
                    base = f"layers.{prefix}.experts.{e}"
                    bank[e] = (
                        reader.get_tensor(f"{base}.w1.weight"),
                        reader.get_tensor(f"{base}.w1.weight_scale"),
                        reader.get_tensor(f"{base}.w2.weight"),
                        reader.get_tensor(f"{base}.w2.weight_scale"),
                    )
            streams, _ = ref_model.forward_block(
                streams, block, state, args,
                expert_banks={block: bank} if bank else {},
                dense_mxfp8=dense_mxfp8, kv_fp8=kv_fp8, indexer_fp8=indexer_fp8,
            )
        hidden = ref.wide_residual_readout(
            streams, state["model.wide_residual_readout.read_logit"], state["model.norm.weight"], eps,
        )
        logits = ref.lm_head_logits_fp32(hidden, state["lm_head.weight"])
        print(f"{name}: {time.perf_counter() - t1:.1f}s", flush=True)
        return hidden, logits

    variants = {
        "reference_fp8": (True, True, True),
        "bf16_dense": (False, True, True),
        "serving": (False, False, True),
        "all_bf16": (False, False, False),
    }
    results = {}
    for name, (dense, kv, idx) in variants.items():
        hidden, logits = run_variant(name, dense, kv, idx)
        results[name] = {"hidden": hidden, "logits": logits}

    targets = ids[PREFIX_TOKENS:]
    t_positions = slice(PREFIX_TOKENS - 1, len(ids) - 1)

    def continuation_summary(logits):
        sel = logits[t_positions].float()
        lp = torch.log_softmax(sel, dim=-1)
        tgt = torch.tensor(targets, dtype=torch.long)
        nll = float(-lp[torch.arange(len(targets)), tgt].mean().item())
        pred = sel.argmax(-1).tolist()
        return {
            "nll": nll,
            "pred": pred,
            "top1_accuracy": sum(int(p == t) for p, t in zip(pred, targets)) / len(targets),
            "greedy_path_matches": pred == targets,
        }

    report = {"input_ids": ids, "prefix_tokens": PREFIX_TOKENS, "targets": targets, "variants": {}}
    print(f"\ntarget continuation tokens: {targets}", flush=True)
    for name, res in results.items():
        summ = continuation_summary(res["logits"])
        gpu_m = {"hidden": _metrics(gpu_hidden, res["hidden"]), "logits": _metrics(gpu_logits, res["logits"])}
        top1_match = torch.equal(gpu_logits.argmax(-1), res["logits"].argmax(-1))
        report["variants"][name] = {**summ, "gpu_vs_cpu": gpu_m, "gpu_top1_match": bool(top1_match)}
        print(f"{name}: continuation NLL={summ['nll']:.5f} top1_acc={summ['top1_accuracy']:.3f} "
              f"greedy_path={summ['greedy_path_matches']} pred={summ['pred']} | vs GPU "
              f"logits rms_rel={gpu_m['logits']['rms_rel']:.4g} max_abs={gpu_m['logits']['max_abs']:.4g} "
              f"hidden rms_rel={gpu_m['hidden']['rms_rel']:.4g} top1_match={top1_match}", flush=True)

    gpu_summ = continuation_summary(gpu_logits)
    report["gpu_serving"] = gpu_summ
    print(f"GPU serving dump: continuation NLL={gpu_summ['nll']:.5f} top1_acc={gpu_summ['top1_accuracy']:.3f} "
          f"greedy_path={gpu_summ['greedy_path_matches']} pred={gpu_summ['pred']}", flush=True)

    pairs = [
        ("bf16_dense_vs_reference", "bf16_dense", "reference_fp8"),
        ("serving_vs_bf16_dense_KV_delta", "serving", "bf16_dense"),
        ("all_bf16_vs_serving_indexer_delta", "all_bf16", "serving"),
        ("serving_vs_reference_combined", "serving", "reference_fp8"),
    ]
    report["pairs"] = {}
    print("\ncomponent deltas (logits):", flush=True)
    for pname, a, b in pairs:
        lm = _metrics(results[a]["logits"], results[b]["logits"])
        hm = _metrics(results[a]["hidden"], results[b]["hidden"])
        top1_all = torch.equal(results[a]["logits"].argmax(-1), results[b]["logits"].argmax(-1))
        nll_a = continuation_summary(results[a]["logits"])["nll"]
        nll_b = continuation_summary(results[b]["logits"])["nll"]
        report["pairs"][pname] = {"logits": lm, "hidden": hm, "all_position_top1_match": bool(top1_all),
                                  "nll_delta": nll_a - nll_b}
        print(f"  {pname}: logits rms_rel={lm['rms_rel']:.4g} max_abs={lm['max_abs']:.4g} "
              f"hidden rms_rel={hm['rms_rel']:.4g} top1_all_match={top1_all} "
              f"NLL delta={nll_a - nll_b:+.5f}", flush=True)

    if REPORT:
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"report written: {REPORT}", flush=True)
    reader.close()

    serving = results["serving"]
    serving_vs_gpu = _metrics(gpu_logits, serving["logits"])["rms_rel"]
    all_finite = all(torch.isfinite(r["logits"]).all() and torch.isfinite(r["hidden"].float()).all()
                     for r in results.values()) and torch.isfinite(gpu_logits).all()
    # N2.8 is a measurement pass: the serving path must reproduce the same-precision
    # CPU reference within BF16 accumulation tolerance and follow the greedy path;
    # the reference-vs-serving precision choices are reported as measured deltas.
    ok = bool(all_finite and serving_vs_gpu < 0.05 and gpu_summ["greedy_path_matches"])
    print("PASS (measured precision deltas reported above)" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
