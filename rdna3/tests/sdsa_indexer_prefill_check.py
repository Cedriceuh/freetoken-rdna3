"""Real-weight check: paged Triton prefill indexer scoring (tensor-core bf16 dots over the
132-byte slab) vs the eager torch fp32 path and exact top-k selection on Mistral block-3."""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("SDSA_CHECK_DEVICE", "cuda")
TOKENS = int(os.environ.get("SDSA_CHECK_TOKENS", "2600"))


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kernel.triton.sdsa import (
        quantize_indexer_q, read_indexer_k_rows, sdsa_indexer_scores, sdsa_topk_rows,
        write_indexer_k_rows,
    )
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged_prefill
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args, parse_config
    from freetoken.models.mistral5_nano.attention import Mistral5SDSA
    from freetoken.models.mistral5_nano.weight import map_weight_name
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    device = torch.device(DEVICE)
    torch.manual_seed(13)
    hf = cached_load_hf_config(MODEL)
    args = load_args(hf)
    mc = parse_config(hf)

    raw = {}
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
    state = {}
    for name, tensor in raw.items():
        mapped = map_weight_name(name, args)
        if mapped is None or not mapped.startswith("model.layers.3.self_attn."):
            continue
        key = mapped[len("model.layers.3.self_attn."):]
        if key in expected:
            state[key] = tensor.to(device=device, dtype=expected[key].dtype)
    op.load_state_dict(state)

    hidden = (torch.randn(TOKENS, args.hidden_size, device=device, dtype=torch.bfloat16) * 0.5)
    with torch.inference_mode():
        index = op.indexer.forward(hidden)
        q_fp8, q_scale = quantize_indexer_q(index.q, amax_floor=args.dsa_fp8_indexer_q_amax_floor)
        rows = write_indexer_k_rows(index.k, amax_floor=args.dsa_fp8_indexer_k_amax_floor)
        weights_out = index.w.float() * q_scale * (128 * 4) ** -0.5
    torch.cuda.synchronize()

    pages = (TOKENS + 63) // 64
    # pretend the physical pages are scattered, so the page table is actually consulted
    page_ids = torch.randperm(pages, device=device, dtype=torch.int32) + 3
    slab = torch.zeros(int(page_ids.max().item()) + pages + 1, 64, 132, dtype=torch.uint8, device=device)
    padded_rows = torch.zeros(pages * 64, 132, dtype=torch.uint8, device=device)
    padded_rows[:TOKENS] = rows
    slab[page_ids.to(torch.int64)] = padded_rows.view(pages, 64, 132)
    slab = slab.view(-1, 132)
    bt_row = page_ids.contiguous()

    visible = torch.arange(1, TOKENS + 1, device=device, dtype=torch.int32)
    chunk = 64
    got_idx = torch.empty((TOKENS, 2048), dtype=torch.int32, device=device)
    keep_first = {}
    sample = sorted({t for t in (0, 1, 2, 63, 64, 65, 128, 511, 512, 1024, 1536, 2047, 2048, TOKENS - 2, TOKENS - 1)
                     if 0 <= t < TOKENS})
    for s0 in range(0, TOKENS, chunk):
        s1 = min(s0 + chunk, TOKENS)
        vis = visible[s0:s1]
        logits = torch.empty((s1 - s0, TOKENS), dtype=torch.float32, device=device)
        with torch.inference_mode():
            sdsa_indexer_scores_paged_prefill(q_fp8[s0:s1], weights_out[s0:s1], slab, bt_row, vis, logits)
            got_idx[s0:s1] = sdsa_topk_rows(logits, vis, 2048)
        for t in sample:
            if s0 <= t < s1:
                keep_first[t] = logits[t - s0:t - s0 + 1, :t + 1].clone()
    torch.cuda.synchronize()
    # eager torch reference for all rows, vectorized in 64-row query chunks over the same gathered slab
    k_codes_all, k_scale_all = read_indexer_k_rows(
        torch.stack([
            slab.index_select(0, (bt_row[j].to(torch.int64) * 64 + torch.arange(64, device=device)).long())
            for j in range(pages)
        ]).reshape(-1, 132)
    )
    max_diff = 0.0
    mismatches = 0
    for s0 in range(0, TOKENS, chunk):
        s1 = min(s0 + chunk, TOKENS)
        with torch.inference_mode():
            old = sdsa_indexer_scores(q_fp8[s0:s1], weights_out[s0:s1], k_codes_all[:TOKENS], k_scale_all[:TOKENS])
            want = sdsa_topk_rows(old, visible[s0:s1], 2048)
        a = want.sort(dim=1).values
        b = got_idx[s0:s1].sort(dim=1).values
        mismatches += int((a != b).any(dim=1).sum().item())
        for t in sample:
            if s0 <= t < s1:
                d = (old[t - s0:t - s0 + 1, :t + 1] - keep_first[t]).abs().max().item()
                max_diff = max(max_diff, d)
    print(f"rows {TOKENS} sampled logits {len(sample)} max diff {max_diff:.3g} selection mismatches {mismatches}/{TOKENS}")
    assert max_diff < 1e-4 and mismatches == 0
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
