"""Real-weight check: Mistral 5 Nano MTP draft GPU forward vs the CPU reference (TP=1)."""
from __future__ import annotations

import dataclasses
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("MTP_CHECK_DEVICE", "cuda")
TOKENS = int(os.environ.get("MTP_CHECK_TOKENS", "4"))


def _ref_key(raw: str) -> str:
    if raw in ("mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"):
        return "mtp." + raw[len("mtp_"):]
    if raw.startswith("mtp_linear."):
        return "mtp.eagle_linear." + raw.split(".", 1)[1]
    assert raw.startswith("mtp_layers.0."), raw
    rest = raw[len("mtp_layers.0."):]
    if rest == "shortcut_moe_pre_norm.weight":
        return "mtp.layers.0.shortcut_norm.weight"
    if rest.startswith("attention."):
        rest = rest[len("attention."):]
        if rest.startswith("wo.") or rest.startswith("wq.") or rest.startswith("wk.") or rest.startswith("wv.") \
                or rest.startswith("indexer."):
            return "mtp.layers.0.self_attn." + rest
        raise ValueError(raw)
    if rest.startswith(("gate.weight", "router_biases", "routed_expert_", "shared_experts.")):
        return "mtp.layers.0.mlp." + rest
    return "mtp.layers.0." + rest


def main() -> int:
    from freetoken.core import Batch, Context, get_global_ctx, set_global_ctx
    from freetoken.distributed import set_tp_info
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import parse_config
    from freetoken.models.mistral5_nano import reference_model as ref
    from freetoken.models.mistral5_nano.args import load_args
    from freetoken.models.mistral5_nano.mtp import Mistral5MTPDraft, draft_config
    from freetoken.models.mistral5_nano.weight import iter_mtp_expert_pieces
    from freetoken.attention import create_attention_backend
    from freetoken.kvcache import create_kvcache_pool
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    set_tp_info(rank=0, size=1)
    device = torch.device(DEVICE)
    torch.manual_seed(31)
    hf = cached_load_hf_config(MODEL)
    args = load_args(hf)
    cfg = dataclasses.replace(parse_config(hf), moe_strategy="fused", decode_target="gpu")
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=None))
    t0 = time.time()
    draft = Mistral5MTPDraft.load(cfg, target, MODEL, device, torch.bfloat16)
    torch.cuda.synchronize()
    print(f"draft loaded in {time.time() - t0:.1f}s", flush=True)

    dcfg = draft_config(cfg)
    ctx = Context(page_size=64)
    ctx.page_table = torch.arange(2 * 1024, dtype=torch.int64, device=device).view(2, 1024)
    set_global_ctx(ctx)
    pool = create_kvcache_pool(model_config=dcfg, num_pages=16, page_size=64, dtype=torch.bfloat16, device=device)
    ctx.kv_cache = pool
    backend = create_attention_backend("sdsa_sparse", dcfg)
    ctx.attn_backend = backend

    T = TOKENS
    req = SimpleNamespace(cached_len=0, device_len=T, extend_len=T, table_idx=0)
    batch = Batch(reqs=[req], phase="prefill")
    batch.padded_reqs = [req]
    batch.positions = torch.arange(T, dtype=torch.int32, device=device)
    batch.out_loc = ctx.page_table[0, :T]
    backend.prepare_metadata(batch)
    embeds = (torch.randn(T, cfg.hidden_size, device=device, dtype=torch.bfloat16) * 0.3)
    prev_hidden = torch.randn(T, cfg.hidden_size, device=device, dtype=torch.bfloat16) * 0.3
    with torch.inference_mode():
        with ctx.forward_batch(batch, kv_cache=pool, attn_backend=backend):
            got = draft.forward_hidden(embeds, prev_hidden)
    torch.cuda.synchronize()

    # CPU reference state from the raw checkpoint and all 512 MTP expert pieces
    reader = ShardReader(MODEL, torch.device("cpu"))
    state = {}
    for raw in reader.names():
        if raw.startswith("mtp") and ".experts." not in raw:
            state[_ref_key(raw)] = reader.get_tensor(raw)
    reader.close()
    experts = {}
    for layer_id, e0, e1, piece in iter_mtp_expert_pieces(MODEL, cfg):
        assert layer_id == 0 and e1 == e0 + 1
        experts[e0] = (
            piece["w1"][0], piece["w1_scale"][0], piece["w2"][0], piece["w2_scale"][0],
        )
    print(f"reference state {len(state)} tensors, {len(experts)} experts", flush=True)
    with torch.inference_mode():
        out = ref.mtp_forward(
            embeds.cpu(), prev_hidden.cpu(), state, args,
            experts=experts, lm_head_weight=torch.zeros(1, cfg.hidden_size),
            dense_mxfp8=False,
        )
    want = out["hidden"].float()
    gotc = got.cpu().float()
    diff = (gotc - want).abs()
    rms_rel = (diff.pow(2).mean().sqrt() / (want.pow(2).mean().sqrt() + 1e-8)).item()
    print(f"hidden max_abs {diff.max().item():.4f} rms_rel {rms_rel:.4f} "
          f"scale {want.abs().max().item():.3f} finite {torch.isfinite(gotc).all().item()}")
    assert torch.isfinite(gotc).all() and rms_rel < 0.1, rms_rel
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
