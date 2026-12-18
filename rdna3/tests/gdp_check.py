"""GPU layer check: Mistral 5 Nano GDP mixer (layer 0) vs the N0.7 CPU reference.

Loads the real layer-0 GDP weights from the consolidated checkpoint and compares a
single-sequence prefill plus decode steps (mutating the FP32 recurrent state and the
BF16 conv state in place) with ``models/mistral5_nano/reference.py:gdp_mixer``.
Also checks repeat determinism.

Run in the ROCm image with the tree and checkpoint mounted::

    HIP_VISIBLE_DEVICES=0 python /src/rdna3/tests/gdp_check.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
DEVICE = os.environ.get("GDP_CHECK_DEVICE", "cuda")
PROMPT_TOKENS = int(os.environ.get("GDP_CHECK_TOKENS", "6"))
DECODE_STEPS = int(os.environ.get("GDP_CHECK_DECODE", "2"))

# max |ours-ref| thresholds (recorded in progress-mistral5-nano.md after measuring)
TOL_OUT = float(os.environ.get("GDP_TOL_OUT", "1e-2"))
TOL_STATE = float(os.environ.get("GDP_TOL_STATE", "1e-2"))
TOL_CONV = float(os.environ.get("GDP_TOL_CONV", "2e-2"))


def _metrics(ours: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a, b = ours.float(), ref.float()
    diff = (a - b).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    rel = (diff.max().item() / (b.abs().max().item() + 1e-8)) if diff.numel() else 0.0
    return max_abs, rel


def main() -> int:
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.loader import ShardReader
    from freetoken.models.mistral5_nano import load_args, parse_config
    from freetoken.models.mistral5_nano.gdp import Mistral5GDP
    from freetoken.models.mistral5_nano.weight import map_weight_name
    from freetoken.models.mistral5_nano.reference import gdp_mixer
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

    ref_w = {
        "wq": raw["layers.0.attention.wq.weight"],
        "wk": raw["layers.0.attention.wk.weight"],
        "wv": raw["layers.0.attention.wv.weight"],
        "wo_gate": raw["layers.0.attention.wo_gate.weight"],
        "w_beta": raw["layers.0.attention.w_beta.weight"],
        "w_decay": raw["layers.0.attention.w_decay.weight"],
        "q_conv1d": raw["layers.0.attention.q_conv1d.weight"],
        "k_conv1d": raw["layers.0.attention.k_conv1d.weight"],
        "v_conv1d": raw["layers.0.attention.v_conv1d.weight"],
        "A_log": raw["layers.0.attention.decay.A_log"].float(),
        "dt_bias": raw["layers.0.attention.decay.dt_bias"].float(),
        "o_norm": raw["layers.0.attention.o_norm.weight"],
        "wo": raw["layers.0.attention.wo.weight"],
    }
    H, VH, KH = args.gdp_n_qk_heads, args.gdp_v_head_dim, args.gdp_qk_head_dim
    conv_dim = args.gdp_n_qk_heads * args.gdp_qk_head_dim * (1 + args.gdp_num_householder) \
        + args.gdp_n_v_heads * args.gdp_v_head_dim * args.gdp_num_householder
    hidden = args.hidden_size
    x_prefill = torch.randn(PROMPT_TOKENS, hidden, dtype=torch.bfloat16)
    x_decode = [
        torch.randn(1, hidden, dtype=torch.bfloat16) for _ in range(DECODE_STEPS)
    ]

    def fresh_gpu_state():
        return (
            torch.zeros(1, H, VH, KH, dtype=torch.float32, device=device),
            torch.zeros(1, conv_dim, args.gdp_conv_kernel - 1, dtype=torch.bfloat16, device=device),
        )

    def run_gpu_prefill(x: torch.Tensor, st: torch.Tensor, cv: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor([0], dtype=torch.int32, device=device)
        cu = torch.tensor([0, x.shape[0]], dtype=torch.int32, device=device)
        has_init = torch.tensor([False], dtype=torch.bool, device=device)
        return op.forward(
            x.to(device), state_source=st, conv_state_source=cv, indices=idx,
            cu_seqlens=cu, has_initial_state=has_init, is_prefill=True,
        )

    def run_gpu_decode(x: torch.Tensor, st: torch.Tensor, cv: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor([0], dtype=torch.int32, device=device)
        return op.forward(
            x.to(device), state_source=st, conv_state_source=cv, indices=idx, is_prefill=False,
        )

    st_gpu, cv_gpu = fresh_gpu_state()
    out_prefill = run_gpu_prefill(x_prefill, st_gpu, cv_gpu)
    torch.cuda.synchronize()
    state_after_prefill = st_gpu.clone()
    conv_after_prefill = cv_gpu.clone()
    out_prefill_repeat = run_gpu_prefill(x_prefill, *fresh_gpu_state())
    deterministic_prefill = torch.equal(out_prefill, out_prefill_repeat)

    ref_state = torch.zeros(H, VH, KH, dtype=torch.float32)
    ref_conv = torch.zeros(conv_dim, args.gdp_conv_kernel - 1, dtype=torch.bfloat16)
    ref_prefill = gdp_mixer(
        x_prefill, **ref_w, num_heads=H, num_householder=args.gdp_num_householder,
        head_k_dim=KH, head_v_dim=VH, eps=args.rms_norm_eps,
        conv_kernel_dim=args.gdp_conv_kernel, state=ref_state, conv_state=ref_conv,
    )
    p_out = _metrics(out_prefill.cpu(), ref_prefill["output"])
    p_state = _metrics(state_after_prefill[0].cpu(), ref_prefill["state"])
    p_conv = _metrics(conv_after_prefill[0].cpu(), ref_prefill["conv_state"])
    print(f"prefill {PROMPT_TOKENS} tok: out max_abs={p_out[0]:.4g} rel={p_out[1]:.4g}"
          f" | state max_abs={p_state[0]:.4g} rel={p_state[1]:.4g}"
          f" | conv max_abs={p_conv[0]:.4g} rel={p_conv[1]:.4g}"
          f" | deterministic={deterministic_prefill}", flush=True)

    ok = (
        p_out[0] <= TOL_OUT and p_state[0] <= TOL_STATE and p_conv[0] <= TOL_CONV
        and deterministic_prefill
    )

    st_gpu = state_after_prefill.clone()
    cv_gpu = conv_after_prefill.clone()
    cur_state = ref_prefill["state"]
    cur_conv = ref_prefill["conv_state"]
    for step, x_t in enumerate(x_decode):
        # determinism of the decode path on the same inputs/state
        st_save, cv_save = st_gpu.clone(), cv_gpu.clone()
        out_t = run_gpu_decode(x_t, st_gpu, cv_gpu)
        out_t_repeat = run_gpu_decode(x_t, st_save, cv_save)
        deterministic = torch.equal(out_t, out_t_repeat) and torch.equal(st_gpu, st_save)
        ref_t = gdp_mixer(
            x_t, **ref_w, num_heads=H, num_householder=args.gdp_num_householder,
            head_k_dim=KH, head_v_dim=VH, eps=args.rms_norm_eps,
            conv_kernel_dim=args.gdp_conv_kernel, state=cur_state, conv_state=cur_conv,
        )
        d_out = _metrics(out_t.cpu(), ref_t["output"])
        d_state = _metrics(st_gpu[0].cpu(), ref_t["state"])
        d_conv = _metrics(cv_gpu[0].cpu(), ref_t["conv_state"])
        print(f"decode step {step}: out max_abs={d_out[0]:.4g} rel={d_out[1]:.4g}"
              f" | state max_abs={d_state[0]:.4g} rel={d_state[1]:.4g}"
              f" | conv max_abs={d_conv[0]:.4g} rel={d_conv[1]:.4g}"
              f" | deterministic={deterministic}", flush=True)
        ok = ok and d_out[0] <= TOL_OUT and d_state[0] <= TOL_STATE and d_conv[0] <= TOL_CONV and deterministic
        cur_state, cur_conv = ref_t["state"], ref_t["conv_state"]
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
