"""Real-weight check: paged Triton indexer logits + full-width qsa_block_topk vs the eager
torch path and sdsa_topk_rows on Mistral block-3 (checkpoint layers.5) at kv_len > 2048."""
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
    from freetoken.kernel.triton.qsa import qsa_block_topk
    from freetoken.kernel.triton.sdsa import (
        quantize_indexer_q, read_indexer_k_rows, sdsa_indexer_scores, sdsa_topk_rows,
        write_indexer_k_rows,
    )
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args, parse_config
    from freetoken.models.mistral5_nano.attention import Mistral5SDSA
    from freetoken.models.mistral5_nano.weight import map_weight_name
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    device = torch.device(DEVICE)
    torch.manual_seed(11)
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
    columns = 262144  # full capture width
    bt = torch.zeros(1, columns // 64, device=device, dtype=torch.int32)
    bt[0, :pages] = torch.arange(pages, device=device, dtype=torch.int32)
    sel = torch.arange(TOKENS - 8, TOKENS, device=device, dtype=torch.int32)
    T = sel.numel()
    t2r = torch.zeros(T, device=device, dtype=torch.int32)
    seq = torch.tensor([TOKENS], device=device, dtype=torch.int32)
    logits_new = torch.empty(T, columns, device=device, dtype=torch.float32)
    visible = torch.empty(T, device=device, dtype=torch.int32)
    with torch.inference_mode():
        sdsa_indexer_scores_paged(
            q_fp8[sel], weights_out[sel], rows, bt, t2r, sel, seq, logits_new, visible,
            num_progs=32,
        )
    torch.cuda.synchronize()
    print("visible", visible.tolist())
    offsets = torch.arange(64, device=device)
    for j in range(T):
        t = int(sel[j])
        vis = t + 1
        assert int(visible[j]) == vis
        pids = torch.arange((vis + 63) // 64, device=device)
        slots = (pids[:, None] * 64 + offsets[None, :]).reshape(-1)[:vis]
        k_codes, k_scale = read_indexer_k_rows(rows.index_select(0, slots))
        old = sdsa_indexer_scores(
            q_fp8[t : t + 1], weights_out[t : t + 1], k_codes, k_scale
        )
        new = logits_new[j : j + 1, :vis]
        d = (old - new).abs().max().item()
        vis_t = torch.tensor([vis], device=device, dtype=torch.int32)
        want = sdsa_topk_rows(old, vis_t, 2048)
        got = torch.empty(1, 2048, device=device, dtype=torch.int32)
        from freetoken.kernel.triton.qsa import qsa_block_topk_scratch_width
        sw = qsa_block_topk_scratch_width(columns, 2048)
        scratch = torch.empty(1, sw, device=device, dtype=torch.int32) if sw else None
        qsa_block_topk(logits_new[j : j + 1], visible[j : j + 1], got, scratch)
        same = torch.equal(want, got)
        set_same = torch.equal(want.sort(dim=1).values, got.sort(dim=1).values)
        print(f"row {t} vis {vis} logits max_abs {d:.3g} topk_exact {same} set_equal {set_same}")
        assert d < 1e-4 and same
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
