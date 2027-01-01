"""Opt-in (FREETOKEN_INT8_DENSE=1): weight-only INT8 for the dense bf16 projections, converted in place after loading.

The routed experts are already NVFP4; everything else a checkpoint leaves bf16 (attention, GDN, shared expert,
hyper-connections, PLE projections, LM head) is read in full on every decode token and dominates batch-1 decode
on RDNA3. Each selected linear keeps an int8 ``[N, K]`` weight and a per-output-row fp32 scale (symmetric,
amax / 127), halving those bytes and the VRAM they hold (the freed memory goes to the MoE / KV pools, which are
sized after the weights).

- decode (one row per decoding request, up to ``FREETOKEN_INT8_ROWS_MAX`` = 8): split-K int8 GEMV
  (``kernel/triton/int8_gemv.py``), each row computed as it would be alone (batch-invariant)
- prefill / larger batches: the weight is dequantized to the activation dtype for the call, then F.linear

Lossy (per-row int8): validated on the author's hardware with proxy benches and a 29-bug agentic bench (same
score with and without), not bit-exact against bf16. Tuned for <= 8 concurrent requests.

Enable with ``FREETOKEN_INT8_DENSE=1``. Routers (``mlp.gate``, ``mlp.shared_expert_gate``) stay bf16: a flipped
expert choice costs more than their bytes. The Qwen VL vision tower (``visual``) stays bf16 too: it only runs on
prefill, where int8 saves no time, and streams its weights from host RAM. ``FREETOKEN_INT8_DENSE_SKIP`` adds
comma-separated substrings of the module path (attribute path from the model root, e.g. ``lm_head,hyper_connection``)
to keep in bf16.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.utils import init_logger, note_vram_release_race, release_cached_vram

logger = init_logger(__name__)

_ALWAYS_SKIP = (".mlp.gate", ".mlp.shared_expert_gate", ".visual")
# FREETOKEN_INT8_PREFILL_DEQUANT (default triton): a prefill's weight dequantization in one Triton pass, the same bits
# as torch.mul's; "torch": torch.mul
_TRITON_DEQUANT = os.environ.get("FREETOKEN_INT8_PREFILL_DEQUANT", "triton") == "triton"


def enabled() -> bool:
    return os.environ.get("FREETOKEN_INT8_DENSE", "0") == "1"


def _skip_list() -> tuple[str, ...]:
    extra = tuple(filter(None, (p.strip() for p in os.environ.get("FREETOKEN_INT8_DENSE_SKIP", "").split(","))))
    return _ALWAYS_SKIP + extra


class Int8WeightOnlyLinearMethod:
    """Replaces an unquantized linear's method after conversion (duck-typed like LinearMethod.apply/finalize)."""

    online = False  # QuantMethod's flag, which the engine reads on every op's method

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        if layer.bias is None and x.is_cuda and x.dim() == 2 and x.dtype is torch.bfloat16 and x.stride(-1) == 1:
            from freetoken.kernel import int8_gemm_wmma
            from freetoken.kernel.triton.int8_gemv import gemv_int8, rows_max

            if int8_gemm_wmma.takes(x, layer.weight):  # FREETOKEN_INT8_WMMA
                return int8_gemm_wmma.gemm_int8_wmma(x, layer.weight, layer.weight_scale)

            # one row per decoding request; beyond rows_max rows (prefill) the dequantized GEMM below is cheaper
            if x.shape[0] == 1 or (1 < x.shape[0] <= rows_max(*layer.weight.shape) and x.is_contiguous()):
                return gemv_int8(x, layer.weight, layer.weight_scale)
        return F.linear(x, self.dense(layer, x.dtype), layer.bias.to(x.dtype) if layer.bias is not None else None)

    def dense(self, layer: Any, dtype: torch.dtype) -> torch.Tensor:
        """The weight a prompt's product reads, in ``dtype``. int8 * fp32 computes in fp32 and rounds once: the bits of
        (weight.float() * scale).to(dtype), without the full-size fp32 temporary."""
        w = torch.empty(layer.weight.shape, dtype=dtype, device=layer.weight.device)
        if _TRITON_DEQUANT and dtype is torch.bfloat16 and layer.weight.is_cuda and layer.weight.is_contiguous():
            from freetoken.kernel.triton.int8_dequant import dequant_int8_rows

            dequant_int8_rows(layer.weight, layer.weight_scale, w)
        else:
            torch.mul(layer.weight, layer.weight_scale[:, None], out=w)
        return w

    def finalize(self, layer: Any) -> None:
        pass


def has_dense_weight(op: Any) -> bool:
    """Whether ``dense_weight`` gives one."""
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    return op.bias is None and (isinstance(op.quant_method, Int8WeightOnlyLinearMethod)
                                or isinstance(op.quant_method, UnquantizedLinearMethod) and op.weight.dtype is torch.bfloat16)


def dense_weight(op: Any) -> torch.Tensor | None:
    """The bf16 weight of a projection without bias, dequantized if it is int8: for a prompt whose products run by blocks
    of rows. None for another scheme."""
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    if op.bias is not None:
        return None
    if isinstance(op.quant_method, Int8WeightOnlyLinearMethod):
        return op.quant_method.dense(op, torch.bfloat16)
    if isinstance(op.quant_method, UnquantizedLinearMethod) and op.weight.dtype is torch.bfloat16:
        return op.weight
    return None


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-row int8: ``w ~= q * scale``. The same bits on the host and on the GPU."""
    wf = w.float()
    # by a tensor of w's device: PyTorch turns a GPU division by a number into a product with its rounded reciprocal
    scale = wf.abs().amax(dim=1).clamp_min(1e-12) / torch.full((1,), 127.0, device=w.device)
    q = torch.round(wf / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, scale


_GPU_ROWS = 4096  # rows quantized at once on the GPU: a vocabulary's head would take 3 GiB of fp32 temporaries


def _quantize_on_gpu(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    scale = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    for lo in range(0, w.shape[0], _GPU_ROWS):
        q[lo:lo + _GPU_ROWS], scale[lo:lo + _GPU_ROWS] = quantize_rows(w[lo:lo + _GPU_ROWS])
    return q, scale


def compacts() -> bool:
    """Whether the engine re-allocates the converted model's tensors (``compact_device_tensors``) before it reads the
    free memory."""
    return os.environ.get("FREETOKEN_INT8_COMPACT", "1") == "1"


def convert_model(root: Any, compacted: bool = False) -> tuple[int, int]:
    """Convert every eligible bf16 linear under ``root``; returns (layers converted, bytes freed). ``compacted``: the
    caller re-allocates the tensors afterwards, so the holes this leaves in the allocator's segments do not matter."""
    from freetoken.layers.base import BaseOP
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    skip = _skip_list() + tuple(getattr(root, "int8_dense_skip", ()))
    seen: set[int] = set()
    converted = freed = 0

    def eligible(op: Any, path: str) -> bool:
        method = getattr(op, "quant_method", None)
        w = getattr(op, "weight", None)
        # match on the attribute path, not ``op.prefix``: the routers are built without one
        return (isinstance(method, UnquantizedLinearMethod) and isinstance(w, torch.Tensor) and w.dim() == 2
                and w.dtype is torch.bfloat16 and not any(path.endswith(s) or s + "." in path + "." for s in skip)
                and getattr(op, "tied_embedding", None) is None)

    def walk(op: Any, path: str) -> None:
        nonlocal converted, freed, on_gpu
        if id(op) in seen:
            return
        seen.add(id(op))
        if eligible(op, path):
            names.append(path)
            device = op.weight.device
            freed += op.weight.numel() * op.weight.element_size()
            if compacted and device.type == "cuda":
                w, op.weight = op.weight, None
                q, scale = _quantize_on_gpu(w)
                del w
            else:
                # on the host: fp32 temporaries on the GPU would grow the caching allocator and the small int8 tensors
                # would then pin those segments, so the post-weights free-memory reading (which sizes the MoE and KV
                # pools) would not see the saving at all
                w_host = op.weight.to("cpu")
                op.weight = None
                q, scale = quantize_rows(w_host)
                del w_host
            freed -= q.numel() + scale.numel() * 4
            op.weight = q.to(device)
            op.weight_scale = scale.to(device)
            op.quant_method = Int8WeightOnlyLinearMethod()
            converted += 1
            on_gpu = on_gpu or device.type == "cuda"
        for key, value in vars(op).items():
            if isinstance(value, BaseOP):
                walk(value, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, BaseOP):
                        walk(item, f"{path}.{key}.{i}")

    names: list[str] = []
    on_gpu = False
    before = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    walk(root, "")
    if torch.cuda.is_available():
        release_cached_vram()
        logger.info_rank0(f"INT8 weight-only: device free memory {before / 2**30:.2f} -> "
                          f"{torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB")
    kinds = sorted({".".join(p.split(".")[-2:]) for p in names})
    logger.info_rank0(f"INT8 weight-only: {converted} dense linears converted, {freed / 2**30:.2f} GiB freed per rank; "
                      f"kinds: {', '.join(kinds)} (kept bf16: {', '.join(skip)})")
    if on_gpu:
        from freetoken.kernel import int8_gemm_wmma
        from freetoken.kernel.triton import int8_gemv

        if int8_gemm_wmma.available():
            int8_gemm_wmma._module()  # as below
            logger.info_rank0(f"INT8 weight-only: {int8_gemm_wmma.MIN_ROWS}-{int8_gemm_wmma.MAX_ROWS} rows on the matrix "
                              "cores (FREETOKEN_INT8_WMMA)")

        if int8_gemv._EXACT_HIP:
            from freetoken.kernel.int8_gemv_exact import _module

            _module()  # built and loaded now, not inside the first captured graph
            logger.info_rank0("INT8 weight-only: decode GEMVs at 1-8 rows by the HIP kernels with the same sums "
                              "(FREETOKEN_INT8_EXACT_GEMV)")
    return converted, freed


# FREETOKEN_INT8_JOIN (default 1): two int8 projections of the same input that a module names (``int8_joined``) lie one after
# the other in VRAM after the compaction, so a decode step reads both in one launch: each output row is its own sum over
# the same tile, so the same bits
_JOIN = os.environ.get("FREETOKEN_INT8_JOIN", "1") != "0"
JOIN_ROWS = 8


def _joined_keys(root: Any, state: dict[str, torch.Tensor]) -> dict[str, str]:
    """State key of a module's first joined int8 tensor -> the key of the one to place right after it."""
    from freetoken.layers.base import iter_ops

    key_of = {id(v): k for k, v in state.items() if v.is_cuda}
    pairs: dict[str, str] = {}
    for op in iter_ops(root) if _JOIN else ():
        ops = op.int8_joined() if hasattr(op, "int8_joined") else ()
        if len(ops) != 2 or not all(isinstance(o.quant_method, Int8WeightOnlyLinearMethod) and o.bias is None for o in ops):
            continue
        (a, b), names = ops, ("weight", "weight_scale")
        if a.weight.shape[1] == b.weight.shape[1] and all(id(getattr(o, n)) in key_of for o in ops for n in names):
            pairs.update({key_of[id(getattr(a, n))]: key_of[id(getattr(b, n))] for n in names})
    return pairs


def joined_weight(a: Any, b: Any) -> Any:
    """What ``Int8WeightOnlyLinearMethod.apply`` reads as one layer whose output is ``a``'s then ``b``'s, when the
    compaction placed ``b`` right after ``a`` and the three shapes take the same tiles; else None."""
    if not all(isinstance(o.quant_method, Int8WeightOnlyLinearMethod) and o.bias is None and o.weight.is_cuda
               for o in (a, b)):
        return None
    from freetoken.kernel.triton.int8_gemv import _config

    (na, k), (nb, kb) = a.weight.shape, b.weight.shape
    if k != kb or not _config(na, k) == _config(nb, k) == _config(na + nb, k):
        return None
    for first, second in ((a.weight, b.weight), (a.weight_scale, b.weight_scale)):
        if (not first.is_contiguous() or not second.is_contiguous()
                or first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
                or second.data_ptr() != first.data_ptr() + first.numel() * first.element_size()):
            return None
    return SimpleNamespace(weight=a.weight.as_strided((na + nb, k), (k, 1)), bias=None,
                           weight_scale=a.weight_scale.as_strided((na + nb,), (1,)))


def joined_takes(joint: Any, x: torch.Tensor) -> bool:
    """Whether ``x``'s rows run on the decode GEMVs, whose bits do not depend on the joined shape."""
    from freetoken.kernel import int8_gemm_wmma

    return (joint is not None and x.dim() == 2 and x.shape[0] <= JOIN_ROWS and x.dtype is torch.bfloat16
            and x.is_contiguous() and not int8_gemm_wmma.takes(x, joint.weight))


def compact_device_tensors(root: Any) -> None:
    """Re-allocate every device tensor of the model's state in one pass, largest first.

    Freeing the bf16 weights leaves holes in allocator segments that still hold neighbouring weights; the pools
    sized next are large single allocations that cannot use those holes, and the free-memory reading does not
    count them. A round trip of the model state (``load_state_dict`` assigns, it does not copy) through one block of
    the free VRAM, or through the host when the card has no room for a second copy, rebuilds the segments densely. Tensors shared between keys stay shared (moved once by identity). The int8 projections a
    module reads together (FREETOKEN_INT8_JOIN) are placed one after the other.
    """
    if not torch.cuda.is_available():
        return
    before = torch.cuda.mem_get_info()[0]
    moved = _rebuild(root)
    if not moved:
        return
    # not before _rebuild's last local is gone: a view left in one keeps the whole block of copies, and the next small
    # tensor settles in it for good
    release_cached_vram()
    logger.info_rank0(f"INT8 weight-only: compacted {moved} device tensors, free memory "
                      f"{before / 2**30:.2f} -> {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB")


def _rebuild(root: Any) -> int:
    """``compact_device_tensors`` without its last release; returns the tensors moved."""
    state = root.state_dict()
    device_keys = {k for k, v in state.items() if v.is_cuda}
    if not device_keys:
        return 0
    device = state[next(iter(device_keys))].device
    aside = _SpareBlock([v for v in state.values() if v.is_cuda])
    host_by_id: dict[int, torch.Tensor] = {}
    host = {}
    for k, v in state.items():
        if v.is_cuda and id(v) not in host_by_id:  # copy each shared tensor once (setdefault would copy every key)
            host_by_id[id(v)] = aside.copy(v)
        host[k] = host_by_id[id(v)] if v.is_cuda else v
    after = _joined_keys(root, state)
    del state, v
    # the copies on the GPU stay out of the model meanwhile: one that prepares its weights at load would do it on them
    root.load_state_dict({k: torch.empty_like(t, device="meta") if t.is_cuda else t for k, t in host.items()})
    release_cached_vram()
    dev_by_id: dict[int, torch.Tensor] = {}
    order = sorted(host, key=lambda k: -(host[k].numel() * host[k].element_size()))
    placed = {}
    for a, b in after.items():
        order.remove(b)
        order.insert(order.index(a) + 1, b)
    for k in order:
        v = host[k]
        if k in after and id(v) not in dev_by_id and id(host[after[k]]) not in dev_by_id:
            second = host[after[k]]
            both = torch.cat([v, second]).to(device)
            dev_by_id[id(v)], dev_by_id[id(second)] = both[: v.shape[0]], both[v.shape[0]:]
        if k in device_keys and id(v) not in dev_by_id:  # one device allocation per shared tensor, no throwaway copy
            dev_by_id[id(v)] = v.clone() if v.is_cuda else v.to(device)
        placed[k] = dev_by_id[id(v)] if k in device_keys else v
    root.load_state_dict(dict(placed))  # load_state_dict empties the dict it is given
    release_cached_vram()
    _verify_copies(placed, host, device_keys)
    return len(device_keys)


class _SpareBlock:
    """Room for a second copy of ``tensors`` in the free VRAM, as one allocation larger than any hole they leave, so that
    nothing of it ends up in their segments; without the room the copies go to the host."""

    _MARGIN = 2 << 30  # what the driver counts and HIP does not (a desktop's buffers), and the first new segments
    # the allocator takes 2 MiB at a time (20 for a small block) and hands out the rest: a weight placed in that rest would
    # keep the whole block reserved
    _GRAIN = 32 << 20

    def __init__(self, tensors: list[torch.Tensor]) -> None:
        self._block, self._used = None, 0
        size = sum(self._room(t) for t in {id(t): t for t in tensors}.values())
        size = -(-size // self._GRAIN) * self._GRAIN
        release_cached_vram()
        if tensors and torch.cuda.mem_get_info()[0] >= size + self._MARGIN:
            try:
                self._block = torch.empty(size, dtype=torch.uint8, device=tensors[0].device)
            except torch.OutOfMemoryError:
                release_cached_vram()

    @staticmethod
    def _room(t: torch.Tensor) -> int:
        return (t.numel() * t.element_size() + 511) // 512 * 512

    def copy(self, t: torch.Tensor) -> torch.Tensor:
        if self._block is None or not t.is_contiguous() or not t.numel():
            return t.to("cpu")  # keeps the strides of a transposed weight
        size = t.numel() * t.element_size()
        out = self._block[self._used:self._used + size].view(t.dtype).view(t.shape)
        self._used += self._room(t)
        out.copy_(t)
        if not torch.equal(out.view(torch.uint8), t.contiguous().view(torch.uint8)):
            return t.to("cpu")  # see _verify_copies: a machine that loses writes into VRAM just released
        return out


def _verify_copies(placed: dict[str, torch.Tensor], host: dict[str, torch.Tensor], keys: Any, settle: float = 1.0,
                   rounds: int = 8) -> None:
    """Every re-allocated tensor must read back as its host copy; one that does not is copied again, then refused.

    Reported on two RX 7900 XTX: most tensors came back different from this round trip (zeros, another tensor's
    data), two read-backs in a row could differ, and values right just after it were wrong seconds later: something
    still wrote into the freshly allocated memory after the copies. So once a difference is seen, the tensors are
    copied again and must then read back right twice, ``settle`` seconds apart, before the load goes on.
    """
    def differing() -> list[str]:
        return [k for k in host if k in keys and not torch.equal(placed[k] if host[k].is_cuda else placed[k].to("cpu"), host[k])]

    def names(bad: list[str]) -> str:
        return f"{', '.join(bad[:4])}{', ...' if len(bad) > 4 else ''}"

    bad = differing()
    if not bad:
        return
    # writes into VRAM allocated right after a release do not hold on this machine: every later release waits
    note_vram_release_race()
    logger.warning("INT8 weight-only: this machine loses writes into VRAM re-allocated right after a release; every "
                   "later release of cached VRAM waits before the memory is used again (FREETOKEN_VRAM_RELEASE_SETTLE)")
    clean = 0
    for _ in range(rounds):
        if bad:
            logger.warning(f"INT8 weight-only: {len(bad)} tensors differ from their host copy after the compaction "
                           f"({names(bad)}); copying them again")
            for k in bad:
                placed[k].copy_(host[k])
            clean = 0
        else:
            clean += 1
            if clean == 2:
                return
        time.sleep(settle)
        bad = differing()
    raise RuntimeError(
        f"INT8 weight-only: the device tensors do not keep their host copy's values after the compaction "
        f"({len(bad)} differ at the last read-back{': ' + names(bad) if bad else ''}): the device copies are not "
        "reliable on this machine; start with FREETOKEN_INT8_COMPACT=0 and report it")


__all__ = ["compact_device_tensors", "convert_model", "dense_weight", "enabled", "quantize_rows", "Int8WeightOnlyLinearMethod"]
