"""GPU check: Mistral 5 Nano full 40-block model forward on real weights (N2.6).

Loads the consolidated dense weights (sharded for TP=1) into the family model, loads
the 29-bank MXFP4 expert cache through the offload cache path, runs a greedy prompt
with deterministic repeat, and optionally dumps hidden/logits for CPU-reference
parity. Run in the ROCm image with the tree and checkpoint mounted::

    HIP_VISIBLE_DEVICES=1 python /src/rdna3/tests/model_check.py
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
DEVICE = os.environ.get("MODEL_CHECK_DEVICE", "cuda")
PROMPT_IDS = [int(x) for x in os.environ.get("MODEL_CHECK_PROMPT", "2599,9056,1398,10188,1460").split(",") if x]
GEN_TOKENS = int(os.environ.get("MODEL_CHECK_GEN", "8"))
PARITY_TOKENS = int(os.environ.get("MODEL_CHECK_PARITY_TOKENS", "2"))
CACHE_SLOTS = int(os.environ.get("MODEL_CHECK_CACHE_SLOTS", "640"))
DUMP = os.environ.get("MODEL_CHECK_DUMP", "")
SEQ_IDS = [int(x) for x in os.environ.get("MODEL_CHECK_SEQ_IDS", "").split(",") if x]
SEQ_DUMP = os.environ.get("MODEL_CHECK_SEQ_DUMP", "")
EXPERT_PARALLEL = os.environ.get("MODEL_CHECK_EXPERT_PARALLEL", "0") == "1"


def _decode_tekken(ids: list[int]) -> str:
    import base64
    import json

    path = os.path.join(MODEL, "tekken.json")
    if not os.path.isfile(path):
        return " ".join(str(i) for i in ids)
    data = json.load(open(path, encoding="utf-8"))
    specials = {t["rank"]: t["token_str"] for t in data["special_tokens"]}
    vocab = data["vocab"]
    out: list[bytes | str] = []
    for tid in ids:
        if tid < len(specials):
            out.append(specials.get(tid, ""))
        elif 1000 <= tid < 1000 + len(vocab):
            out.append(base64.b64decode(vocab[tid - 1000]["token_bytes"]))
        else:
            out.append(f"<{tid}>")
    # decode UTF-8 byte runs, keeping special strings visible
    text = []
    buf = bytearray()
    def flush():
        if buf:
            text.append(bytes(buf).decode("utf-8", errors="replace"))
            buf.clear()
    for item in out:
        if isinstance(item, bytes):
            buf.extend(item)
        else:
            flush()
            text.append(item)
    flush()
    return "".join(text)


def main() -> int:
    from freetoken.attention.sdsa_sparse import SDSASparseAttnBackend
    from freetoken.core import Context, set_global_ctx
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.kvcache.sdsa_pool import SDSAKVCache
    from freetoken.layers import iter_moe_layers
    from freetoken.layers.quantization import QuantBackend, set_quant_backend, set_quant_config
    from freetoken.models.mistral5_nano import load_args, make_quant_config, parse_config
    from freetoken.models.mistral5_nano.model import MistralLarge5ForCausalLM
    from freetoken.models.mistral5_nano.quant import Mistral5QuantConfig
    from freetoken.models.mistral5_nano.weight import iter_weights
    from freetoken.moe.expert_banks import load_expert_banks
    from freetoken.moe.offload_cache import OffloadMoeCache, attach_offload_moe_cache
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    assert try_get_tp_info() is None
    set_tp_info(rank=0, size=1)
    set_quant_backend(QuantBackend.parse(None))
    device = torch.device(DEVICE)
    torch.manual_seed(7)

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
            raise ValueError(f"unexpected dense weight {name}")
        dense[name] = tensor.to(device=device, dtype=want.dtype)
    missing = sorted(set(meta_state) - set(dense))
    if missing:
        raise ValueError(f"missing dense weights: {missing[:8]}")
    model.load_state_dict(dense)
    del dense, meta_state
    gc.collect()
    torch.cuda.synchronize(device)
    print(f"dense loaded in {time.perf_counter() - t0:.1f}s; GPU allocated "
          f"{torch.cuda.memory_allocated(device) / 2**30:.2f} GiB", flush=True)

    layers = sorted(iter_moe_layers(model), key=lambda lay: lay.layer_id)
    print(f"MoE offload layers: {len(layers)} slots {[l.layer_id for l in layers][:3]}..{layers[-1].layer_id}", flush=True)
    method = layers[0].quant_method
    t1 = time.perf_counter()
    banks = load_expert_banks(
        MODEL, mc, method=method, device=device, dummy=False,
        parallel=EXPERT_PARALLEL, workers=8, chunk=8 << 20,
    )
    print(f"expert banks loaded ({banks.quant_format}, {banks.kernel}): {time.perf_counter() - t1:.1f}s", flush=True)
    cache = OffloadMoeCache(
        num_layers=mc.num_moe_layers,
        num_experts=mc.num_experts,
        cache_size=CACHE_SLOTS,
        device=device,
        cache_policy="lru",
        prefill_overlap=False,
        quant_format=banks.quant_format,
        decode_target="gpu",
        layout=method.layout(),
        max_slots=method.slot_limit(),
    )
    cache.set_bank_sources(banks.sources)
    attach_offload_moe_cache(model, cache)
    print(f"MoE cache ready: {cache.cache_size} slots", flush=True)

    # Runtime context: SDSA KV pool + linear (GDP) state pool + eager SDSA backend.
    page_width = 256
    num_pages = page_width // 64 + 1
    page_table = torch.zeros((2, page_width), dtype=torch.int32, device=device)
    page_table[0] = torch.arange(page_width, dtype=torch.int32, device=device)
    page_table[1].fill_(page_width)
    ctx = Context(page_size=64)
    ctx.page_table = page_table
    ctx.kv_cache = SDSAKVCache(
        num_kv_heads=mc.num_kv_heads,
        num_layers=mc.num_layers + mc.mtp_layers,
        head_dim=mc.head_dim,
        num_pages=num_pages,
        page_size=64,
        dtype=torch.bfloat16,
        device=device,
        index_head_dim=args.index_head_dim,
        num_index_layers=len(args.sdsa_layer_ids),
        layer_ids=args.sdsa_layer_ids,
    )
    ctx.linear_state_pool = LinearStatePool(
        group=mc.linear_attention_group(),
        num_slots=2,
        dtype=torch.bfloat16,
        device=device,
        tp_size=1,
    )
    set_global_ctx(ctx)
    backend = SDSASparseAttnBackend(mc)
    ctx.attn_backend = backend
    print(f"runtime pools ready: kv pages {num_pages}, linear states "
          f"{tuple(ctx.linear_state_pool.recurrent_states.shape)}", flush=True)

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
            is_prefill=(phase == "prefill"), is_decode=(phase != "prefill"),
            size=1,
            input_ids=torch.tensor(ids, dtype=torch.int32, device=device),
            positions=torch.tensor(positions, dtype=torch.int32, device=device),
            out_loc=torch.tensor(out_loc, dtype=torch.int32, device=device),
            mm_embeds=None, mm_rows=None,
            fla_metadata=None, linear_table_idx=None,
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

    def prefill(input_ids: list[int]):
        batch = make_batch(input_ids, list(range(len(input_ids))), list(range(len(input_ids))), "prefill", 0)
        with ctx.forward_batch(batch):
            hidden = model.model.forward(batch.input_ids, batch)
        logits = model.lm_head.logits(hidden)
        return hidden, logits

    def decode(token: int, pos: int, cached_len: int):
        batch = make_batch([token], [pos], [pos], "decode", cached_len)
        with ctx.forward_batch(batch):
            hidden = model.model.forward(batch.input_ids, batch)
        logits = model.lm_head.logits(hidden)
        return hidden, logits

    with torch.inference_mode():
        # Parity dump: first PARITY_TOKENS of the prompt on fresh state.
        if DUMP:
            reset_runtime()
            parity_ids = PROMPT_IDS[:PARITY_TOKENS]
            hidden, logits = prefill(parity_ids)
            torch.cuda.synchronize(device)
            torch.save({
                "input_ids": parity_ids,
                "hidden": hidden.float().cpu(),
                "logits": logits.float().cpu(),
            }, DUMP)
            print(f"dumped parity tensors -> {DUMP} (hidden {tuple(hidden.shape)}, logits {tuple(logits.shape)})", flush=True)
        if SEQ_IDS:
            reset_runtime()
            hidden_seq, logits_seq = prefill(SEQ_IDS)
            torch.cuda.synchronize(device)
            if SEQ_DUMP:
                torch.save({
                    "input_ids": SEQ_IDS,
                    "hidden": hidden_seq.float().cpu(),
                    "logits": logits_seq.float().cpu(),
                }, SEQ_DUMP)
                print(f"dumped sequence tensors -> {SEQ_DUMP} (ids={SEQ_IDS}, hidden {tuple(hidden_seq.shape)}, "
                      f"logits {tuple(logits_seq.shape)})", flush=True)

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
        out1, logits_dtype = greedy_run()
        print(f"greedy run 1 ({GEN_TOKENS} tokens) in {time.perf_counter() - t2:.1f}s: {out1} "
              f"logits_dtype={logits_dtype}", flush=True)
        print("decoded:", repr(_decode_tekken(out1)), flush=True)
        t3 = time.perf_counter()
        out2, _ = greedy_run()
        deterministic = out1 == out2
        print(f"greedy run 2 in {time.perf_counter() - t3:.1f}s: {out2} deterministic={deterministic}", flush=True)

    ok = deterministic and logits_dtype == torch.float32 and len(out1) == GEN_TOKENS
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
