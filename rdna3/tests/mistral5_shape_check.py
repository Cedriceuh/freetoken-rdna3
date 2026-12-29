"""CPU meta-model shape check: Mistral 5 Nano TP=1/TP=2 dense weight sharding.

Reads only the safetensors headers of the consolidated checkpoint (no tensor data),
shards each mapped dense tensor for the current TP rank, and compares the result with
the meta model's state dict shapes (keys, shapes, 29 offload MoE bank layers). The vision
encoder is whole on rank 0 and absent from the others.

    python /src/rdna3/tests/mistral5_shape_check.py
"""
from __future__ import annotations

import dataclasses
import json
import os
import struct
import sys

import torch

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


def main() -> int:
    from freetoken.distributed import info as dinfo
    from freetoken.layers import OffloadMoELayer, iter_moe_layers
    from freetoken.models.mistral5_nano import parse_config, make_quant_config
    from freetoken.models.mistral5_nano.model import MistralLarge5ForCausalLM
    from freetoken.models.mistral5_nano.weight import _shard_for_rank, map_vision_weight_name, map_weight_name
    from freetoken.utils import cached_load_hf_config
    from freetoken.utils.torch_utils import torch_dtype

    headers = {}
    for name in sorted(os.listdir(MODEL)):
        if not name.endswith(".safetensors"):
            continue
        path = os.path.join(MODEL, name)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for key, meta in hdr.items():
            if key != "__metadata__":
                headers[key] = meta
    hf = cached_load_hf_config(MODEL)
    mc0 = parse_config(hf)
    args = mc0.mistral5_args
    quant = make_quant_config(hf, model_path=MODEL)
    dense_total = sum(1 for raw in headers if map_weight_name(raw, args) is not None)
    print(f"headers: {len(headers)} tensors, {dense_total} dense mapped, expert tensors "
          f"{sum(1 for raw in headers if '.experts.' in raw)}", flush=True)

    ok = True
    for size in (1, 2):
        for rank in range(size):
            dinfo._TP_INFO = dinfo.DistributedInfo(rank=rank, size=size)
            mc = dataclasses.replace(mc0, quant=quant, moe_strategy="offload", decode_target="gpu")
            with torch.device("meta"), torch_dtype(torch.bfloat16):
                model = MistralLarge5ForCausalLM(mc)
            state = model.state_dict()
            mapped_seen, missing, bad, casts = set(), [], [], 0
            for raw, meta in headers.items():
                visual = map_vision_weight_name(raw) if rank == 0 else None
                mapped = visual or map_weight_name(raw, args)
                if mapped is None:
                    continue
                mapped_seen.add(mapped)
                t = torch.empty(meta["shape"], dtype=_DTYPES.get(meta["dtype"], torch.uint8), device="meta")
                shard = (t.flatten(1) if t.dim() == 4 else t) if visual else _shard_for_rank(mapped, t, args, rank, size)
                want = state.get(mapped)
                if want is None:
                    missing.append(mapped)
                    continue
                if tuple(want.shape) != tuple(shard.shape):
                    bad.append((mapped, tuple(want.shape), tuple(shard.shape)))
                if want.dtype != shard.dtype:
                    casts += 1
            extra = sorted(set(state) - mapped_seen)
            layers = sorted(iter_moe_layers(model), key=lambda l: l.layer_id)
            offload_ok = len(layers) == 29 and all(isinstance(l, OffloadMoELayer) for l in layers) \
                and [l.layer_id for l in layers] == list(range(29))
            print(f"rank {rank}/{size}: keys={len(state)} missing={len(missing)} extra={len(extra)} "
                  f"shape_mismatch={len(bad)} dtype_casts={casts} offload_layers={len(layers)} "
                  f"slots_ok={offload_ok}", flush=True)
            if missing or extra or bad or not offload_ok:
                ok = False
                if missing:
                    print("  missing:", missing[:5], flush=True)
                if extra:
                    print("  extra:", extra[:5], flush=True)
                if bad:
                    print("  bad:", bad[:5], flush=True)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
