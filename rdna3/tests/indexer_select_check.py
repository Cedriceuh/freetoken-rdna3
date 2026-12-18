"""N4.1 indexer selection: FP8 vs BF16 DSA indexer beyond the 2048-key top-k cap.

Loads the real block-3 (checkpoint ``layers.5``) indexer weights, builds a hidden
state sequence of >2048 tokens from real Tekken token embeddings of this repo's
documentation text, and compares the causal top-2048 key selections of the FP8
indexer against the BF16 indexer (same weights and inputs).  Run on a GPU in the
ROCm image with the tree and checkpoint mounted::

    HIP_VISIBLE_DEVICES=1 python /src/rdna3/tests/indexer_select_check.py
"""
from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("INDEXER_CHECK_DEVICE", "cuda")
TOKENS = int(os.environ.get("INDEXER_CHECK_TOKENS", "2600"))
TOPK = 2048


def _topk_sets(logits: torch.Tensor, topk: int) -> torch.Tensor:
    """Causal top-k per row with the reference tie rule (lower position first)."""
    t_len, seq = logits.shape
    causal = torch.tril(torch.ones(t_len, seq, dtype=torch.bool, device=logits.device))
    masked = torch.where(causal & torch.isfinite(logits), logits, torch.full_like(logits, float("-inf")))
    order = torch.argsort(-masked, dim=1, stable=True)[:, :topk]
    # rows before the cap keep all valid positions; pad the rest with -1
    return torch.where(causal.gather(1, order), order, torch.full_like(order, -1))


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args
    from freetoken.models.mistral5_nano import reference as ref
    from freetoken.tokenizer.tekken import load_tekken_tokenizer
    from freetoken.utils import cached_load_hf_config

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    device = torch.device(DEVICE)
    torch.manual_seed(0)
    hf = cached_load_hf_config(MODEL)
    args = load_args(hf)

    # Real text -> real token embeddings (hidden [T, hidden]).
    tok = load_tekken_tokenizer(os.path.join(MODEL, "tekken.json"))
    text = ""
    for rel in ("docs/rdna3/how-it-works.md", "docs/rdna3/profiling.md", "README.md"):
        path = os.path.join("/src", rel)
        if os.path.isfile(path):
            text += open(path, encoding="utf-8").read()
    ids = tok.encode(text, add_special_tokens=False)
    while len(ids) < TOKENS:
        ids += ids
    ids = ids[:TOKENS]
    reader = ShardReader(MODEL, torch.device("cpu"))
    try:
        emb = reader.get_tensor("tok_embeddings.weight")
    finally:
        reader.close()
    hidden = emb[torch.tensor(ids, dtype=torch.long)].to(device=device, dtype=torch.bfloat16)

    raw: dict[str, torch.Tensor] = {}
    reader = ShardReader(MODEL, torch.device("cpu"))
    try:
        for name in reader.names():
            if name.startswith("layers.5.attention.indexer."):
                raw[name] = reader.get_tensor(name)
    finally:
        reader.close()
    prefix = "model.layers.3.self_attn.indexer."
    state = {prefix + k[len("layers.5.attention.indexer."):]: v.to(device) for k, v in raw.items()}
    common = dict(
        hidden=hidden,
        q_input_norm_weight=state[prefix + "q_input_norm.weight"],
        q_input_norm_bias=state[prefix + "q_input_norm.bias"],
        wq_b=state[prefix + "wq_b.weight"],
        wk=state[prefix + "wk.weight"],
        weights_proj=state[prefix + "weights_proj.weight"],
        k_norm_weight=state[prefix + "k_norm.weight"],
        k_norm_bias=state[prefix + "k_norm.bias"],
        n_heads=args.index_n_heads,
        head_dim=args.index_head_dim,
        q_amax_floor=args.dsa_fp8_indexer_q_amax_floor,
        k_amax_floor=args.dsa_fp8_indexer_k_amax_floor,
        norm_eps=args.indexer_norm_eps,
        hidden_norm_eps=args.indexer_norm_eps,
        mxfp8_wq_b=False,
    )
    t0 = time.perf_counter()
    with torch.inference_mode():
        idx_fp8 = ref.sdsa_indexer(fp8=True, **common)
        idx_bf16 = ref.sdsa_indexer(fp8=False, **common)
        top_fp8 = _topk_sets(idx_fp8["logits"], TOPK)
        top_bf16 = _topk_sets(idx_bf16["logits"], TOPK)
    torch.cuda.synchronize()
    print(f"T={TOKENS} indexer + topk in {time.perf_counter() - t0:.1f}s", flush=True)

    valid_rows = torch.arange(TOKENS, device=device) >= (TOPK - 1)
    a = top_fp8[valid_rows]
    b = top_bf16[valid_rows]
    # Compare the selected SETS per row (intersection of the boolean selection masks).
    nrows = a.shape[0]
    mask_a = torch.zeros(nrows, TOKENS, dtype=torch.bool, device=device)
    mask_b = torch.zeros(nrows, TOKENS, dtype=torch.bool, device=device)
    mask_a.scatter_(1, a.clamp(min=0), True)
    mask_b.scatter_(1, b.clamp(min=0), True)
    same_count = (mask_a & mask_b).sum(dim=1).float()
    overlap = same_count / TOPK
    same = same_count == TOPK
    diff_positions = int((TOPK - same_count).sum().item())
    logits = idx_fp8["logits"].float() - idx_bf16["logits"].float()
    finite = torch.isfinite(idx_fp8["logits"]) & torch.isfinite(idx_bf16["logits"])
    rms_rel = (logits[finite].pow(2).mean().sqrt() / idx_bf16["logits"].float()[finite].pow(2).mean().sqrt()).item()
    max_abs = logits[finite].abs().max().item()
    print(
        f"rows>={TOPK}: {int(same.sum())}/{int(same.numel())} exact same selection; "
        f"mean overlap {overlap.mean().item() * 100:.2f}% (min {overlap.min().item() * 100:.2f}%); "
        f"changed slots {diff_positions}/{a.numel()}",
        flush=True,
    )
    print(f"indexer logits fp8 vs bf16: rms_rel={rms_rel:.4g} max_abs={max_abs:.4g}", flush=True)
    # Determinism of the fp8 path
    with torch.inference_mode():
        idx_fp8_b = ref.sdsa_indexer(fp8=True, **common)
        top_fp8_b = _topk_sets(idx_fp8_b["logits"], TOPK)
    det = bool(torch.equal(top_fp8, top_fp8_b))
    print(f"fp8 selection deterministic={det}", flush=True)
    # Report both real selection agreement and whether long-context needs an explicit
    # BF16 indexer option (parallel selection difference expected from E4M3 rounding).
    causal = torch.tril(torch.ones(TOKENS, TOKENS, dtype=torch.bool, device=device))
    finite_all = bool(
        torch.isfinite(idx_fp8["logits"][causal]).all()
        and torch.isfinite(idx_bf16["logits"][causal]).all()
    )
    ok = bool(finite_all and det)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
