"""GPU check: Mistral 5 Nano two-card TP=2 full-model forward (N2.7).

Two processes (rank 0 on the larger card), host/DMA all-reduce enabled, real dense
BF16 weights sharded per rank and the 29-bank MXFP4 expert cache packed to each rank's
intermediate slice (even split or FREETOKEN_TP_SPLIT). Runs a greedy prompt, checks
determinism and compares against the TP=1 dump (`model_check.py`) when present.

    HIP_VISIBLE_DEVICES=1,0 python /src/rdna3/tests/model_tp2_check.py
"""
from __future__ import annotations

import dataclasses
import gc
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
PROMPT_IDS = [int(x) for x in os.environ.get("MODEL_CHECK_PROMPT", "2599,9056,1398,10188,1460").split(",") if x]
GEN_TOKENS = int(os.environ.get("MODEL_CHECK_GEN", "8"))
PARITY_TOKENS = int(os.environ.get("MODEL_CHECK_PARITY_TOKENS", "2"))
CACHE_SLOTS = int(os.environ.get("MODEL_CHECK_CACHE_SLOTS", "640"))
TP1_DUMP = os.environ.get("MODEL_CHECK_TP1_DUMP", "/work/model-check/gpu-parity.pt")
TP2_DUMP = os.environ.get("MODEL_CHECK_TP2_DUMP", "")
EXPERT_PARALLEL = os.environ.get("MODEL_CHECK_EXPERT_PARALLEL", "0") == "1"
TP1_GREEDY = [int(x) for x in os.environ.get("MODEL_CHECK_TP1_GREEDY", "13125,1046,13125,1460,1263,11205,1320,1327").split(",") if x]


def _metrics(name, ours, want):
    a, b = ours.float(), want.float()
    diff = (a - b).abs()
    max_abs = diff.max().item()
    rel_max = max_abs / (b.abs().max().item() + 1e-12)
    rms_rel = diff.pow(2).mean().sqrt().item() / (b.pow(2).mean().sqrt().item() + 1e-12)
    print(f"{name}: max_abs={max_abs:.4g} rel_max={rel_max:.4g} rms_rel={rms_rel:.4g}", flush=True)
    return max_abs, rel_max, rms_rel


def worker(rank: int, port: int) -> None:
    import torch.distributed as dist
    from freetoken.attention.sdsa_sparse import SDSASparseAttnBackend
    from freetoken.core import Context, set_global_ctx
    from freetoken.distributed import DistributedInfo, enable_host_allreduce, set_tp_info
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.kvcache.sdsa_pool import SDSAKVCache
    from freetoken.layers import iter_moe_layers
    from freetoken.layers.quantization import QuantBackend, set_quant_backend, set_quant_config
    from freetoken.models.mistral5_nano import make_quant_config, parse_config
    from freetoken.models.mistral5_nano.model import MistralLarge5ForCausalLM
    from freetoken.models.mistral5_nano.weight import iter_weights
    from freetoken.moe.expert_banks import load_expert_banks
    from freetoken.moe.offload_cache import OffloadMoeCache, attach_offload_moe_cache
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
    cpu_group = dist.new_group(backend="gloo")
    tp_info = DistributedInfo(rank=rank, size=2)
    set_tp_info(rank=rank, size=2)
    set_quant_backend(QuantBackend.parse(None))
    host_ar = enable_host_allreduce(tp_info, cpu_group)
    say = (lambda *a, **k: print(*a, **k)) if rank == 0 else (lambda *a, **k: None)
    say(f"rank {rank}/{2}: host_allreduce={host_ar} TP_SPLIT={os.environ.get('FREETOKEN_TP_SPLIT', '')!r}", flush=True)

    hf = cached_load_hf_config(MODEL)
    mc0 = dataclasses.replace(parse_config(hf), vision_config=None)
    args = mc0.mistral5_args
    quant = make_quant_config(hf, model_path=MODEL)
    set_quant_config(quant)
    mc = dataclasses.replace(mc0, quant=quant, moe_strategy="offload", decode_target="gpu")

    t0 = time.perf_counter()
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        model = MistralLarge5ForCausalLM(mc)
    meta_state = model.state_dict()
    dense = {}
    for name, tensor in iter_weights(MODEL, device, include_moe_experts=False, include_non_moe=True):
        want = meta_state.get(name)
        if want is None:
            raise ValueError(f"rank {rank}: unexpected dense weight {name}")
        dense[name] = tensor.to(device=device, dtype=want.dtype)
    missing = sorted(set(meta_state) - set(dense))
    if missing:
        raise ValueError(f"rank {rank}: missing dense weights {missing[:8]}")
    model.load_state_dict(dense)
    del dense, meta_state
    gc.collect()
    torch.cuda.synchronize(device)
    say(f"rank {rank}: dense loaded in {time.perf_counter() - t0:.1f}s, GPU "
        f"{torch.cuda.memory_allocated(device) / 2**30:.2f} GiB", flush=True)

    layers = sorted(iter_moe_layers(model), key=lambda l: l.layer_id)
    method = layers[0].quant_method
    t1 = time.perf_counter()
    banks = load_expert_banks(
        MODEL, mc, method=method, device=device, dummy=False,
        parallel=EXPERT_PARALLEL, workers=4, chunk=8 << 20,
    )
    say(f"rank {rank}: expert banks {banks.quant_format} loaded in {time.perf_counter() - t1:.1f}s "
        f"(local intermediate {method.cfg.local_intermediate_range})", flush=True)
    cache = OffloadMoeCache(
        num_layers=mc.num_moe_layers, num_experts=mc.num_experts, cache_size=CACHE_SLOTS,
        device=device, cache_policy="lru", prefill_overlap=False,
        quant_format=banks.quant_format, decode_target="gpu",
        layout=method.layout(), max_slots=method.slot_limit(),
    )
    cache.set_bank_sources(banks.sources)
    attach_offload_moe_cache(model, cache)
    say(f"rank {rank}: MoE cache ready ({cache.cache_size} slots)", flush=True)

    page_width = 128
    num_pages = page_width // 64 + 1
    page_table = torch.zeros((2, page_width), dtype=torch.int32, device=device)
    page_table[0] = torch.arange(page_width, dtype=torch.int32, device=device)
    page_table[1].fill_(page_width)
    ctx = Context(page_size=64)
    ctx.page_table = page_table
    ctx.kv_cache = SDSAKVCache(
        num_kv_heads=mc.num_kv_heads, num_layers=mc.num_layers + mc.mtp_layers, head_dim=mc.head_dim,
        num_pages=num_pages, page_size=64, dtype=torch.bfloat16, device=device,
        index_head_dim=args.index_head_dim, num_index_layers=len(args.sdsa_layer_ids),
        layer_ids=args.sdsa_layer_ids,
    )
    ctx.linear_state_pool = LinearStatePool(
        group=mc.linear_attention_group(), num_slots=2, dtype=torch.bfloat16, device=device, tp_size=2,
    )
    set_global_ctx(ctx)
    backend = SDSASparseAttnBackend(mc)
    ctx.attn_backend = backend
    say(f"rank {rank}: pools kv={tuple(ctx.kv_cache._kv_buffer.shape)} "
        f"gdp={tuple(ctx.linear_state_pool.recurrent_states.shape)}", flush=True)

    def make_batch(ids, positions, out_loc, phase, cached_len):
        t_len = len(positions)
        req = SimpleNamespace(
            extend_len=t_len if phase == "prefill" else 1,
            device_len=int(positions[-1]) + 1,
            table_idx=0,
            cached_len=0 if phase == "prefill" else cached_len,
            linear_slot_idx=1,
            mamba_ping_pong=None,
        )
        batch = SimpleNamespace(
            reqs=[req], padded_reqs=[req], phase=phase,
            is_prefill=(phase == "prefill"), is_decode=(phase != "prefill"), size=1,
            input_ids=torch.tensor(ids, dtype=torch.int32, device=device),
            positions=torch.tensor(positions, dtype=torch.int32, device=device),
            out_loc=torch.tensor(out_loc, dtype=torch.int32, device=device),
            mm_embeds=None, mm_rows=None, fla_metadata=None, linear_table_idx=None,
        )
        backend.prepare_metadata(batch)
        return batch

    def reset_runtime():
        ctx.kv_cache._kv_buffer.zero_()
        ctx.kv_cache._index_k_buffer.zero_()
        ctx.linear_state_pool.conv_states.zero_()
        ctx.linear_state_pool.recurrent_states.zero_()
        cache.reset()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def prefill(ids):
        batch = make_batch(ids, list(range(len(ids))), list(range(len(ids))), "prefill", 0)
        with ctx.forward_batch(batch):
            hidden = model.model.forward(batch.input_ids, batch)
        return hidden, model.lm_head.logits(hidden)

    def decode(token, pos, cached_len):
        batch = make_batch([token], [pos], [pos], "decode", cached_len)
        with ctx.forward_batch(batch):
            hidden = model.model.forward(batch.input_ids, batch)
        return hidden, model.lm_head.logits(hidden)

    with torch.inference_mode():
        if rank == 0 and TP1_DUMP and os.path.isfile(TP1_DUMP):
            pass
        # 2-token fresh prefix for parity (save on rank 0 and compare to TP=1 dump later)
        reset_runtime()
        parity_ids = PROMPT_IDS[:PARITY_TOKENS]
        hidden_p, logits_p = prefill(parity_ids)
        torch.cuda.synchronize(device)
        if rank == 0:
            if TP2_DUMP:
                torch.save({"input_ids": parity_ids, "hidden": hidden_p.float().cpu(),
                            "logits": logits_p.float().cpu()}, TP2_DUMP)
                say(f"dumped TP=2 parity -> {TP2_DUMP}", flush=True)
            if TP1_DUMP and os.path.isfile(TP1_DUMP):
                tp1 = torch.load(TP1_DUMP, map_location="cpu", weights_only=False)
                say("TP=2 vs TP=1 parity:", flush=True)
                hm = _metrics("hidden", hidden_p.float().cpu(), tp1["hidden"])
                lm = _metrics("logits", logits_p.float().cpu(), tp1["logits"])
                t1 = tp1["logits"].argmax(-1)
                t2 = logits_p.float().cpu().argmax(-1)
                say(f"top1 tp2={t2.tolist()} tp1={t1.tolist()} match={torch.equal(t1, t2)}", flush=True)

        def greedy_run():
            reset_runtime()
            hidden, logits = prefill(PROMPT_IDS)
            next_id = int(torch.argmax(logits[-1]).item())
            out = [next_id]
            for step in range(GEN_TOKENS - 1):
                pos = len(PROMPT_IDS) + step
                hidden, logits = decode(next_id, pos, pos)
                next_id = int(torch.argmax(logits[-1]).item())
                out.append(next_id)
            torch.cuda.synchronize(device)
            return out, logits.dtype

        t2 = time.perf_counter()
        out1, dtype = greedy_run()
        say(f"greedy run 1 ({GEN_TOKENS} tokens) in {time.perf_counter() - t2:.1f}s: {out1} logits_dtype={dtype}", flush=True)
        t3 = time.perf_counter()
        out2, _ = greedy_run()
        deterministic = out1 == out2
        matches_tp1 = out1 == TP1_GREEDY[:len(out1)] if len(out1) <= len(TP1_GREEDY) else out1[:len(TP1_GREEDY)] == TP1_GREEDY
        say(f"greedy run 2 in {time.perf_counter() - t3:.1f}s: {out2} deterministic={deterministic} "
            f"matches_tp1={matches_tp1}", flush=True)
        ok = deterministic and dtype == torch.float32 and len(out1) == GEN_TOKENS and matches_tp1
        if rank == 0:
            print("PASS" if ok else "FAIL", flush=True)
        dist.barrier(group=cpu_group)
        if not ok:
            raise SystemExit(1)

    dist.destroy_process_group()


def main() -> int:
    import torch.multiprocessing as mp

    os.environ.setdefault("FREETOKEN_HOST_ALLREDUCE", "1")
    os.environ.setdefault("FREETOKEN_DMA_ALLREDUCE", "1")
    os.environ.setdefault("FREETOKEN_HOST_ALLREDUCE_TIMEOUT_S", "120")
    port = int(os.environ.get("MODEL_TP2_PORT", "29647"))
    mp.spawn(worker, args=(port,), nprocs=2, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
