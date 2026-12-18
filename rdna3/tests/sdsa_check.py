"""GPU layer check: Mistral 5 Nano SDSA (block 3) vs the N0.7 CPU reference.

Loads real SDSA weights (checkpoint prefix ``layers.5.*`` -> block 3), runs the op
through the eager SDSA backend/pool over a 72-token prompt (crossing the 64-token
page boundary) plus one decode token, and compares against ``reference_model.sdsa_forward``
with BF16 dense weights, BF16 KV and the FP8 indexer (channel/scale emulation).
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("SDSA_CHECK_DEVICE", "cuda")
PROMPT_TOKENS = int(os.environ.get("SDSA_CHECK_TOKENS", "72"))
TOL_ABS = float(os.environ.get("SDSA_TOL_ABS", "0.0625"))
TOL_REL = float(os.environ.get("SDSA_TOL_REL", "0.02"))


def _metrics(ours: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a, b = ours.float(), ref.float()
    diff = (a - b).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    rel = (diff.max().item() / (b.abs().max().item() + 1e-8)) if diff.numel() else 0.0
    return max_abs, rel


def main() -> int:
    from types import SimpleNamespace

    from freetoken.attention.sdsa_sparse import SDSASparseAttnBackend
    from freetoken.core import Context, set_global_ctx
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kvcache.sdsa_pool import SDSAKVCache
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args, parse_config
    from freetoken.models.mistral5_nano.attention import Mistral5SDSA
    from freetoken.models.mistral5_nano.reference_model import sdsa_forward
    from freetoken.models.mistral5_nano.weight import map_weight_name
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    device = torch.device(DEVICE)
    torch.manual_seed(20261218)

    hf = cached_load_hf_config(MODEL)
    args = load_args(hf)
    mc = parse_config(hf)

    raw: dict[str, torch.Tensor] = {}
    reader = ShardReader(MODEL, torch.device("cpu"))
    try:
        for name in reader.names():
            if name.startswith("layers.5.") and ".experts." not in name:
                raw[name] = reader.get_tensor(name)
    finally:
        reader.close()

    with torch.device(device), torch_dtype(torch.bfloat16):
        op = Mistral5SDSA(mc, layer_id=3)
    expected = op.state_dict()
    state_gpu = {}
    state_cpu = {}
    raw_attn_prefix = "layers.5.attention."
    for raw_name, tensor in raw.items():
        if raw_name.startswith(raw_attn_prefix):
            # reference_model.sdsa_forward uses the checkpoint's wo/wq/wk/wv names.
            state_cpu["model.layers.3.self_attn." + raw_name[len(raw_attn_prefix):]] = tensor
        mapped = map_weight_name(raw_name, args)
        if mapped is None or not mapped.startswith("model.layers.3.self_attn."):
            continue
        key = mapped[len("model.layers.3.self_attn."):]
        if key not in expected:
            continue
        state_gpu[key] = tensor.to(device=device, dtype=expected[key].dtype)
    missing = sorted(set(expected) - set(state_gpu))
    if missing:
        print("MISSING model weights:", missing)
        return 1
    op.load_state_dict(state_gpu)

    hidden = torch.randn(PROMPT_TOKENS, args.hidden_size, dtype=torch.bfloat16)
    hidden_dec = torch.randn(1, args.hidden_size, dtype=torch.bfloat16)
    ref_out, ref_dbg = sdsa_forward(
        hidden, state_cpu, "model.layers.3.self_attn",
        num_heads=args.num_attention_heads, head_dim=args.head_dim,
        index_n_heads=args.index_n_heads, index_head_dim=args.index_head_dim,
        index_topk=args.index_topk, indexer_norm_eps=args.indexer_norm_eps,
        dense_mxfp8=False, kv_fp8=False, indexer_fp8=True,
        q_amax_floor=args.dsa_fp8_indexer_q_amax_floor,
        k_amax_floor=args.dsa_fp8_indexer_k_amax_floor,
        kv_scale_floor=args.dsa_fp8_kv_cache_scale_floor,
    )
    ref_full, _ = sdsa_forward(
        torch.cat([hidden, hidden_dec], dim=0), state_cpu, "model.layers.3.self_attn",
        num_heads=args.num_attention_heads, head_dim=args.head_dim,
        index_n_heads=args.index_n_heads, index_head_dim=args.index_head_dim,
        index_topk=args.index_topk, indexer_norm_eps=args.indexer_norm_eps,
        dense_mxfp8=False, kv_fp8=False, indexer_fp8=True,
        q_amax_floor=args.dsa_fp8_indexer_q_amax_floor,
        k_amax_floor=args.dsa_fp8_indexer_k_amax_floor,
        kv_scale_floor=args.dsa_fp8_kv_cache_scale_floor,
    )

    ctx = Context(page_size=64)
    page_width = 128
    num_pages = page_width // 64 + 1
    pool = SDSAKVCache(
        num_kv_heads=1, num_layers=args.num_layers, head_dim=args.head_dim,
        num_pages=num_pages, page_size=64, dtype=torch.bfloat16, device=device,
        index_head_dim=args.index_head_dim, num_index_layers=1, layer_ids=(3,),
    )
    page_table = torch.zeros((2, page_width), dtype=torch.int32, device=device)
    page_table[0] = torch.arange(page_width, dtype=torch.int32, device=device)
    page_table[1] = page_width  # dummy page
    ctx.page_table = page_table
    ctx.kv_cache = pool
    set_global_ctx(ctx)
    backend = SDSASparseAttnBackend(mc)
    ctx.attn_backend = backend

    req = SimpleNamespace(extend_len=PROMPT_TOKENS, device_len=PROMPT_TOKENS, table_idx=0)
    batch = SimpleNamespace(
        reqs=[req], phase="prefill", size=1,
        positions=torch.arange(PROMPT_TOKENS, dtype=torch.int32, device=device),
        out_loc=torch.arange(PROMPT_TOKENS, dtype=torch.int32, device=device),
    )
    backend.prepare_metadata(batch)
    out_gpu = op.forward(hidden.to(device), batch=batch)
    torch.cuda.synchronize()
    p_out = _metrics(out_gpu.cpu(), ref_out)
    print(f"prefill {PROMPT_TOKENS} tok: out max_abs={p_out[0]:.4g} rel={p_out[1]:.4g}", flush=True)

    # Determinism: zero the pool and rerun the same prefill.
    pool._kv_buffer.zero_()
    pool._index_k_buffer.zero_()
    backend.prepare_metadata(batch)
    out_gpu_repeat = op.forward(hidden.to(device), batch=batch)
    deterministic_prefill = torch.equal(out_gpu, out_gpu_repeat)
    print(f"prefill deterministic={deterministic_prefill}", flush=True)

    # Decode one token at position PROMPT_TOKENS (page 1, after the 64-token boundary).
    req2 = SimpleNamespace(extend_len=1, device_len=PROMPT_TOKENS + 1, table_idx=0)
    batch_dec = SimpleNamespace(
        reqs=[req2], phase="decode", size=1,
        positions=torch.tensor([PROMPT_TOKENS], dtype=torch.int32, device=device),
        out_loc=torch.tensor([PROMPT_TOKENS], dtype=torch.int32, device=device),
    )
    backend.prepare_metadata(batch_dec)
    out_dec = op.forward(hidden_dec.to(device), batch=batch_dec)
    torch.cuda.synchronize()
    d_out = _metrics(out_dec.cpu(), ref_full[PROMPT_TOKENS:PROMPT_TOKENS + 1])
    print(f"decode 1 tok: out max_abs={d_out[0]:.4g} rel={d_out[1]:.4g}", flush=True)

    ok = (
        p_out[0] <= TOL_ABS and p_out[1] <= TOL_REL
        and d_out[0] <= TOL_ABS and d_out[1] <= TOL_REL
        and deterministic_prefill
        and torch.isfinite(out_gpu).all() and torch.isfinite(out_dec).all()
    )
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
