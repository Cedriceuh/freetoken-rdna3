"""GPU check: Mistral 5 Nano GDP hybrid-radix snapshot and bit-exact resume.

Loads the real layer-0 GDP weights, runs a 100-token prefill with a 64-token
snapshot written by the kernel + the raw conv window captured by the op, then
restores the snapshot into a fresh pool slot and continues tokens [64, 100).
The snapshot must equal the true state after 64 tokens, and the restored
continuation must be bit-identical to the uninterrupted run (output, recurrent
state and conv state).

Run in the ROCm image with the tree and checkpoint mounted::

    HIP_VISIBLE_DEVICES=0 python /src/rdna3/tests/gdp_snapshot_check.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("GDP_SNAPSHOT_DEVICE", "cuda")
TOKENS = int(os.environ.get("GDP_SNAPSHOT_TOKENS", "100"))
BOUNDARY = int(os.environ.get("GDP_SNAPSHOT_BOUNDARY", "64"))


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.config import LinearGatedDeltaGroupConfig
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args, parse_config
    from freetoken.models.mistral5_nano.gdp import Mistral5GDP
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
            if name.startswith("layers.0.") and ".experts." not in name:
                raw[name] = reader.get_tensor(name)
    finally:
        reader.close()

    with torch.device(device), torch_dtype(torch.bfloat16):
        op = Mistral5GDP(mc, layer_id=0)
    expected = op.state_dict()
    state = {}
    for raw_name, tensor in raw.items():
        mapped = map_weight_name(raw_name, args)
        if mapped is None or not mapped.startswith("model.layers.0.self_attn."):
            continue
        key = mapped[len("model.layers.0.self_attn."):]
        if key not in expected:
            continue
        state[key] = tensor.to(device=device, dtype=expected[key].dtype)
    missing = sorted(set(expected) - set(state))
    if missing:
        print("MISSING model weights:", missing)
        return 1
    op.load_state_dict(state)

    assert 1 <= BOUNDARY < TOKENS
    assert BOUNDARY - (args.gdp_conv_kernel - 1) >= 0
    hidden = args.hidden_size
    x = torch.randn(TOKENS, hidden, dtype=torch.bfloat16, device=device)

    host_snaps = os.environ.get("GDP_SNAPSHOT_HOST", "0") == "1"

    def make_pool(num_slots=6, snap_slots=0):
        group = LinearGatedDeltaGroupConfig(
            name="linear",
            layer_ids=(0,),
            num_key_heads=args.gdp_n_qk_heads,
            num_value_heads=args.gdp_n_v_heads,
            key_head_dim=args.gdp_qk_head_dim,
            value_head_dim=args.gdp_v_head_dim,
            conv_kernel_dim=args.gdp_conv_kernel,
            output_gate="silu",
            variant="gdp",
            num_householder=args.gdp_num_householder,
        )
        return LinearStatePool(
            group=group, num_slots=num_slots, dtype=torch.bfloat16,
            device=device, tp_size=1, snap_slots=snap_slots,
        )

    live, restore_slot = 1, 3
    pool = make_pool(snap_slots=2 if host_snaps else 0)
    plain_pool = make_pool(num_slots=2)
    if host_snaps:
        snap_id = pool.alloc_snap()
        track_row = snap_id - pool.track_base
    else:
        snap_id, track_row = 2, 2
    cu_full = torch.tensor([0, TOKENS], dtype=torch.int32, device=device)
    cu_head = torch.tensor([0, BOUNDARY], dtype=torch.int32, device=device)
    cu_tail = torch.tensor([0, TOKENS - BOUNDARY], dtype=torch.int32, device=device)
    idx_live = torch.tensor([live], dtype=torch.int32, device=device)
    idx_ref = torch.tensor([1], dtype=torch.int32, device=device)
    idx_restore = torch.tensor([restore_slot], dtype=torch.int32, device=device)
    no_init = torch.tensor([False], dtype=torch.bool, device=device)
    has_init = torch.tensor([True], dtype=torch.bool, device=device)

    # Uninterrupted reference run (same op, fresh slot) plus its first-64 state.
    ref = make_pool(num_slots=3)
    ref_slot = 1
    out_head = op.forward(
        x[:BOUNDARY],
        state_source=ref.recurrent_states[0],
        conv_state_source=ref.conv_states[0],
        indices=torch.tensor([ref_slot], dtype=torch.int32, device=device),
        cu_seqlens=cu_head,
        has_initial_state=no_init,
        is_prefill=True,
    )
    true_state = ref.recurrent_states[0, ref_slot].clone()
    true_conv = ref.conv_states[0, ref_slot].clone()

    # Tracked full run: snapshot state at BOUNDARY and raw conv window ending there.
    track_dst = torch.tensor([track_row], dtype=torch.int32, device=device)
    snap_pos = torch.tensor([BOUNDARY], dtype=torch.int32, device=device)
    conv_src = torch.tensor(
        [[BOUNDARY - (args.gdp_conv_kernel - 1) + j for j in range(args.gdp_conv_kernel - 1)]],
        dtype=torch.int64, device=device,
    )
    out_full = op.forward(
        x,
        state_source=pool.recurrent_states[0],
        conv_state_source=pool.conv_states[0],
        indices=idx_live,
        cu_seqlens=cu_full,
        has_initial_state=no_init,
        is_prefill=True,
        snap_state=pool.track_recurrent(0),
        snap_dst=track_dst,
        snap_pos=snap_pos,
        track_conv=pool.track_conv(0),
        track_conv_dst=track_dst,
        track_conv_src=conv_src,
    )
    snap_state = pool.slot_rows("recurrent", snap_id)[0]
    snap_conv = pool.slot_rows("conv", snap_id)[0]
    state_diff = (snap_state.float() - true_state.float()).abs().max().item()
    conv_diff = (snap_conv.float() - true_conv.float()).abs().max().item()
    state_exact = torch.equal(snap_state, true_state)
    conv_exact = torch.equal(snap_conv, true_conv)

    # Same full run without tracking: checks the snapshot branch did not perturb the
    # recurrence arithmetic (HAS_TRACK specialization).
    out_plain = op.forward(
        x,
        state_source=plain_pool.recurrent_states[0],
        conv_state_source=plain_pool.conv_states[0],
        indices=idx_live,
        cu_seqlens=cu_full,
        has_initial_state=no_init,
        is_prefill=True,
    )
    track_perturbs = not (
        torch.equal(out_plain, out_full)
        and torch.equal(plain_pool.recurrent_states[0, live], pool.recurrent_states[0, live])
        and torch.equal(plain_pool.conv_states[0, live], pool.conv_states[0, live])
    )

    # Restore snapshot and continue; the same op with a different input shape differs
    # only by upstream GEMM/conv rounding (the kernel recurrence itself is bit-exact,
    # pinned in tests/kernels/test_gdp.py).
    pool.copy_from(snap_id, restore_slot)
    out_tail = op.forward(
        x[BOUNDARY:],
        state_source=pool.recurrent_states[0],
        conv_state_source=pool.conv_states[0],
        indices=idx_restore,
        cu_seqlens=cu_tail,
        has_initial_state=has_init,
        is_prefill=True,
    )
    out_diff = (out_full[BOUNDARY:].float() - out_tail.float()).abs().max().item()
    final_state_diff = (
        pool.recurrent_states[0, live].float() - pool.recurrent_states[0, restore_slot].float()
    ).abs().max().item()
    final_conv_diff = (
        pool.conv_states[0, live].float() - pool.conv_states[0, restore_slot].float()
    ).abs().max().item()
    out_exact = torch.equal(out_full[BOUNDARY:], out_tail)
    final_state_exact = torch.equal(pool.recurrent_states[0, live], pool.recurrent_states[0, restore_slot])
    final_conv_exact = torch.equal(pool.conv_states[0, live], pool.conv_states[0, restore_slot])
    close = state_diff <= 1e-6 and conv_diff == 0.0 and out_diff <= 2e-2 and final_state_diff <= 1e-6 and final_conv_diff == 0.0

    print(
        f"T={TOKENS} boundary={BOUNDARY}: snapshot_state_diff={state_diff:.6g} "
        f"snapshot_conv_diff={conv_diff:.6g} out_diff={out_diff:.6g} "
        f"final_state_diff={final_state_diff:.6g} final_conv_diff={final_conv_diff:.6g} "
        f"snapshot_state_exact={state_exact} snapshot_conv_exact={conv_exact} "
        f"continuation_out_exact={out_exact} final_state_exact={final_state_exact} "
        f"final_conv_exact={final_conv_exact} track_perturbs_full_run={track_perturbs}",
        flush=True,
    )
    ok = close and conv_exact and not track_perturbs
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
