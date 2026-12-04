"""The served forward on the card (W6): packed Q8_0 projections through `ggml.mul_mat`, the attention kernels, bf16 tails.

`ServedLayer` is one whole decoder layer in the shape the card runs it -- mHC's stream passes as kernels (K3), the
HCA (K1) or MLA-DSA (K4) attention, and the FFN: layer 0's dense SiTU-GLU through `PackedLinear`, every layer above it
through `GgmlLatentMoE` (K2). The eager modules (`hca.HcaAttention`, `attention.DsaAttention`, `moe.SparseMoE`) stay
the correctness path: fp32, one Python iteration a query, dense weights. Here the file's Q8_0 projections stay
**packed** and are read in place by `ggml.mul_mat` (the B7 measurement: 1,320 GB/s at one row), the 128-token window
plus the compressed rows go through `kernel/triton/ernie_hca.hca_attention` in one launch, and only the small
per-head tail (VHA, the inverse rope, the grouped `wo_a`, the gate, `wo_b`) runs as torch bf16 matmuls.

What is deliberately still the eager code: the compressor (3.2 ms a chunk in B6, small next to the attention it feeds)
-- it computes `Compressor`-shaped rows the same way, and a kernel for it is a separate step.

``PackedLinear`` is the piece every served projection uses: one row-major packed tensor on the device, padded with the
zero rows the MMQ tiles read past the end (``ggml_types.pad_rows``).
"""

from __future__ import annotations

import os

import torch

from freetoken.kernel import ggml
from freetoken.layers.quantization.ggml_types import pad_rows, row_bytes

from .args import Ernie55Args
from .ggml_moe import GgmlLatentMoE
from .hca import compressor_state, pool_block, rotate_tail
from .ops import inv_freq_plain, inv_freq_yarn, rms_norm, situ_glu
from .q8 import Q8_SPLIT, Q8Linear, float_gemv


def projection(info, device: torch.device):
    """A file projection: ``PackedLinear`` (ggml reads it in place), or ``Q8Linear`` under FREETOKEN_ERNIE_Q8_SPLIT=2."""
    if Q8_SPLIT >= 2 and int(info.ggml_type) == 8 and info.ne[0] % 1024 == 0:
        return Q8Linear(info, device)
    return PackedLinear(info, device)


def packed_weight(info, device: torch.device, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    """One GGUF tensor's packed rows ``[rows, row_bytes]`` on the device, with the MMQ tail zeroed.

    ``info`` is a ``GgufTensorInfo``; the rows are ``ne[1]`` wide of ``row_bytes(type, ne[0])`` bytes. A float tensor
    (F32/BF16) comes back as an ordinary dense matrix instead, so a caller never branches on the type.
    """
    from freetoken.layers.quantization.ggml_types import float_dtype

    dtype_file = float_dtype(info.ggml_type)
    if dtype_file is not None:  # an unquantized tensor: a plain [rows, k] matrix
        return torch.from_numpy(info.data()).view(dtype_file).view(*reversed(info.ne)).to(device)
    rows, k = info.ne[1], info.ne[0]
    row = row_bytes(info.ggml_type, k)
    tail = pad_rows(info.ggml_type, k)
    flat = torch.empty(rows + tail, row, dtype=torch.uint8, device=device)
    flat[rows:].zero_()
    flat[:rows].copy_(torch.from_numpy(info.data()).view(rows, row))
    return flat[:rows]


def dense_tensor(info, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """A small tensor (a norm, a sink, the APE, a mixer, the kv_b pair) dequantized once and kept on the device."""
    from freetoken.third_party.gguf import quants

    flat = quants.dequantize(info.data(), info.ggml_type)
    return torch.from_numpy(flat).view(*reversed(info.ne)).to(device=device, dtype=dtype)


# The release's `use_qk_norm` / `qk_norm_type: per_head`: a weightless RMSNorm over each head's 512 dims of the HCA
# query, after wq_b and before RoPE (DeepSeek-V4's C128A attention, which these layers are: models/deepseek_v4/
# attention.py does the same). FREETOKEN_ERNIE_HCA_Q_NORM=0 is the A/B arm of the port's earlier reading (no norm).
_HCA_Q_NORM = os.environ.get("FREETOKEN_ERNIE_HCA_Q_NORM", "1") != "0"


def _head_norm(q: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm(q.float(), None, eps).to(q.dtype) if _HCA_Q_NORM else q


# The DSA layers' selection as a device table built from query tiles (attention.select_rows_table); 0 keeps the
# key-tiled `select_rows` and its per-row lists, the A/B arm.
_DSA_TABLE = os.environ.get("FREETOKEN_ERNIE_DSA_TABLE", "1") != "0"

# The small per-row stages (RMS norms, rotations, SiTU-GLU, the router's ranking) as one launch each
# (kernel/triton/ernie_rows.py); FREETOKEN_ERNIE_FUSED_ROWS=0 keeps the torch forms, the A/B arm.
_FUSED = os.environ.get("FREETOKEN_ERNIE_FUSED_ROWS", "1") != "0"

# A captured decode row without its glue launches (FREETOKEN_ERNIE_STEP_FUSED=0: the torch forms, the A/B arm): the
# cache write and the APE add as one kernel, the attention reading the ring in place from the step's position
# integers (written once a step by the host), the head mix with its rotation, and the gate / the adds / the casts
# folded into the GEMVs around them.
_STEP_FUSED = _FUSED and os.environ.get("FREETOKEN_ERNIE_STEP_FUSED", "1") != "0"
# The fused row's attention with its keys spread over programs (a partial softmax a 64-row chunk, then a merge) instead
# of one program a head block walking every tile: its cost stops following the key count. 0: the sequential kernels.
_ATTN_SPLIT = os.environ.get("FREETOKEN_ERNIE_ATTN_SPLIT", "1") != "0"
# FREETOKEN_ERNIE_ATTN_ROWS=R (0 = off): a prefill chunk's ATTENTION runs R rows at a time while the chunk's experts
# keep its full row count. The attention's per-row tensors (64 heads x 512 a row, several of them in fp32) are the
# chunk's VRAM high-water mark, and nothing in the attention is amortised over rows the way an expert's copy is; a
# piece writes its rows to the cache before the next one reads them, which is what a chunk of R rows does.
_ATTN_ROWS = int(os.environ.get("FREETOKEN_ERNIE_ATTN_ROWS", "0") or 0)
# FREETOKEN_ERNIE_FLASHINDEXER=<flashindexer.safetensors> (empty = off): the release's optional head router for the DSA
# layers' indexer (the ``flashindexer/`` folder of the release, not in the GGUF). A prefill chunk's rows then score
# the history with 8 of the 64 indexer heads (attention.flash_heads); a decode step keeps every head.
_FLASHINDEXER = os.environ.get("FREETOKEN_ERNIE_FLASHINDEXER", "")
_FLASH_HEADS = 8


def flash_router(path: str, layer: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """A DSA layer's ``(gate [heads, hidden] bf16, bias [heads] fp32)`` from the release's FlashIndexer file."""
    from safetensors import safe_open

    prefix = f"model.layers.{layer}.self_attn.core_attention.indexer."
    with safe_open(path, framework="pt") as weights:
        return (weights.get_tensor(prefix + "linear_gate.weight").to(device=device, dtype=torch.bfloat16),
                weights.get_tensor(prefix + "flashindexer_bias").to(device=device, dtype=torch.float32))
_STUB_CPU = os.environ.get("FREETOKEN_ERNIE_STUB_CPU") == "1"


def _norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """The RMS norm of the last dim, in the dtype torch's promotion would give."""
    if not _FUSED:
        return rms_norm(x, weight, eps)
    from freetoken.kernel.triton.ernie_rows import norm_rotate

    dtype = x.dtype if weight is None else torch.result_type(x, weight)
    return norm_rotate(x, weight, eps=eps, out_dtype=dtype)


def _hca_q(q: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, nope: int, eps: float) -> torch.Tensor:
    """The HCA query rows ``[T, heads, D]``: the per-head norm, then the rotation of the tail."""
    if not _FUSED:
        return rotate_tail(_head_norm(q, eps), pos, inv, nope=nope)
    from freetoken.kernel.triton.ernie_rows import norm_rotate

    return norm_rotate(q, None, eps=eps, norm=_HCA_Q_NORM, pos=pos, inv=inv, nope=nope)


def _hca_kv(kv: torch.Tensor, weight: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, nope: int,
            eps: float) -> torch.Tensor:
    """The HCA key/value row: the weighted norm, then the rotation of the tail."""
    if not _FUSED:
        return rotate_tail(rms_norm(kv, weight, eps), pos, inv, nope=nope)
    from freetoken.kernel.triton.ernie_rows import norm_rotate

    return norm_rotate(kv, weight, eps=eps, pos=pos, inv=inv, nope=nope)


class PackedLinear:
    """A file projection read in place: ``x [T, k] @ W [rows, k]^T`` with W packed, or dense when the file is float."""

    def __init__(self, info, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        self.k = info.ne[0]
        self.dtype = dtype
        self.packed = packed_weight(info, device)
        self.is_packed = self.packed.dtype == torch.uint8
        if not self.is_packed:  # a float tensor from the file: keep it in the activation dtype, cast once
            self.packed = self.packed.to(dtype)
        self.qtype = int(info.ggml_type)
        self.out_features = info.ne[1]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_packed:
            return ggml.mul_mat(self.packed, self.qtype, x.to(self.dtype))
        return x.to(self.dtype) @ self.packed.T


class ServedHcaAttention:
    """One HCA layer's attention as the card runs it: packed projections, K1's kernel, bf16 tail."""

    def __init__(self, args: Ernie55Args, index, layer: int, device: torch.device) -> None:
        self.args = args
        self.device = device
        self.dtype = torch.bfloat16
        prefix = f"blk.{layer}."
        self.wq_a = projection(index[prefix + "attn_q_a.weight"], device)
        self.wq_b = projection(index[prefix + "attn_q_b.weight"], device)
        self.wkv = projection(index[prefix + "attn_kv.weight"], device)
        self.gate = projection(index[prefix + "attn_gate.weight"], device)
        self.wo_b = projection(index[prefix + "attn_output_b.weight"], device)
        # every non-projection tensor is dequantized ONCE here: dequantizing per forward was 100 ms a call
        dense = lambda name, dtype=torch.bfloat16: dense_tensor(index[prefix + name], device, dtype)  # noqa: E731
        self.q_norm = dense("attn_q_a_norm.weight")
        self.kv_norm = dense("attn_kv_a_norm.weight")
        self.sink = dense("attn_sinks.weight", torch.float32)
        self.vha = dense("attn_vha.weight")
        # the file's Q8_0 tensors that are not ggml's: kept at the file's size, a GEMV at one row (q8.Q8Linear)
        split = lambda name, **kw: Q8Linear(index[prefix + name], device, split=Q8_SPLIT >= 1, **kw)  # noqa: E731
        self.wo_a = split("attn_output_a.weight", groups=args.output_group_count)
        self.compressor_kv = split("attn_compressor_kv.weight")
        self.compressor_gate = split("attn_compressor_gate.weight")
        self.compressor_norm = dense("attn_compressor_norm.weight")
        self.compressor_ape = dense("attn_compressor_ape.weight")
        self.heads = args.num_heads
        self.kv = args.kv_lora_rank
        self.nope = self.kv - args.qk_rope_head_dim
        self.rope = args.qk_rope_head_dim
        self.window = args.hca_sliding_window
        self.ratio = args.compress_ratio(layer)
        self.groups = args.output_group_count
        self.o_lora = args.output_lora_rank
        self.group_in = self.heads * self.kv // self.groups
        self.eps = args.norm_eps
        self.scale = self.kv**-0.5

    def _compressor(self, xb: torch.Tensor, pos: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The compressor's per-token state (``hca.compressor_state``): the key row and the score with its slot's APE."""
        return self.compressor_kv(xb), self.compressor_gate(xb) + self.compressor_ape[pos % block]

    def forward(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, trace: dict | None = None) -> torch.Tensor:
        from freetoken.kernel.triton.ernie_hca import hca_attention

        tokens = x.shape[0]
        heads, kv, block = self.heads, self.kv, self.ratio
        xb = x.to(self.dtype)
        q_c = _norm(self.wq_a(xb), self.q_norm, self.eps)
        q = _hca_q(self.wq_b(q_c).view(tokens, heads, kv), pos, inv, self.nope, self.eps)
        kv_row = _hca_kv(self.wkv(xb), self.kv_norm, pos, inv, self.nope, self.eps)

        # the compressor: the eager arithmetic (hca.compressor_state / pool_block), its tensors moved here -- the
        # same functions W7b's cache driver uses, so the incremental path and this one cannot drift apart
        state_kv, state_score = self._compressor(xb, pos, block)
        rows = [pool_block(state_kv[start : start + block], state_score[start : start + block],
                           self.compressor_norm, inv, start=start, eps=self.eps, nope=self.nope)
                for start in range(0, tokens - block + 1, block)]
        compressed = torch.stack(rows) if rows else torch.zeros(0, kv, dtype=xb.dtype, device=self.device)

        # the per-query metadata is built on the device: a `torch.tensor([...])` list would be a host->device copy a
        # call (and an uncapturable one -- a CUDA graph refuses a non-pinned H2D)
        absolute = torch.arange(tokens, device=self.device)
        visible = ((absolute + 1) // block).to(torch.int32)
        window_start = (absolute + 1 - self.window).clamp(min=0).to(torch.int32)
        o = hca_attention(q.to(torch.bfloat16), kv_row.to(torch.bfloat16), compressed.to(torch.bfloat16),
                          visible, window_start, self.sink,
                          rope=self.rope, out_dtype=torch.float32)
        return self._tail(o, q_c, tokens, pos, inv, trace)

    def forward_cached(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, cache,
                       trace: dict | None = None, pos0: int | None = None,
                       stage: dict | None = None) -> torch.Tensor:
        """One chunk (or one decode token) through the HCA attention against a layer's ``HcaKVCache`` (W7b).

        The rows go into the cache first, so a chunk's own queries read the rows it just wrote; the key set is the
        cache's window rows followed by the chunk's rows (the window ring, oldest first) and the compressed tier it
        holds. With one row a step the cost is the window plus the pooled rows -- constant in the prefix's length.
        ``pos0`` is the first absolute position, passed by a caller that already knows it as a host integer (a captured
        graph cannot read it back off the tensor). ``stage`` is **K15's captured form**: a dict with ``pos`` (a
        one-element device tensor), ``pool``/``block`` (the cache write's variant) -- then every position-derived value
        is a device value and the shapes are fixed, so one capture serves every position (it requires ``pos >= window``).
        """
        from freetoken.kernel.triton.ernie_hca import hca_attention

        tokens = x.shape[0]
        if stage is not None and self._step_fused(stage, cache, tokens):
            return self._forward_step(x, pos, inv, cache, stage)
        if stage is None and trace is None and 0 < _ATTN_ROWS < tokens:
            # a prefill chunk's attention in row pieces (see _ATTN_ROWS): each piece writes its rows, then reads them
            first = int(pos[0]) if pos0 is None else int(pos0)
            return torch.cat([self.forward_cached(x[lo : lo + _ATTN_ROWS], pos[lo : lo + _ATTN_ROWS], inv, cache,
                                                  None, first + lo) for lo in range(0, tokens, _ATTN_ROWS)], 0)
        heads, kv, block = self.heads, self.kv, self.ratio
        xb = x.to(self.dtype)
        q_c = _norm(self.wq_a(xb), self.q_norm, self.eps)
        q = _hca_q(self.wq_b(q_c).view(tokens, heads, kv), pos, inv, self.nope, self.eps)
        kv_row = _hca_kv(self.wkv(xb), self.kv_norm, pos, inv, self.nope, self.eps)
        state_kv, state_score = self._compressor(xb, pos, block)

        if stage is not None:
            first = stage["pos"].view(1)
            previous = cache.window_rows_device(first - 1)
            cache.append(first, kv_row, state_kv, state_score, norm=self.compressor_norm, inv=inv, eps=self.eps,
                         nope=self.nope, block_index=stage.get("block"), pool=stage.get("pool", True))
            keys = torch.cat([previous, kv_row.to(previous.dtype)], 0)
            visible = ((first + 1) // block).to(torch.int32)
            # `keys` holds the ring (positions first-ring .. first-1) then this row: a query's window is positions
            # 0..first while the prefix is short of the ring (`first + 1` rows, from `ring - first`) and the last
            # `window` rows after it. Both are device values, so one capture serves every position.
            ring = cache.rows.shape[0]
            window_start = (ring - first).clamp(min=1).to(torch.int32)
            window_len = (first + 1).clamp(max=self.window).to(torch.int32)
            o = hca_attention(q.to(torch.bfloat16), keys.to(torch.bfloat16), cache.compressed, visible,
                              window_start, self.sink, rope=self.rope, out_dtype=torch.float32,
                              window_len=window_len)
            return self._tail(o, q_c, tokens, pos, inv, trace)

        pos0 = int(pos[0]) if pos0 is None else int(pos0)
        previous = cache.window_rows(pos0 - 1) if pos0 > 0 else None
        cache.append(pos0, kv_row, state_kv, state_score, norm=self.compressor_norm, inv=inv, eps=self.eps,
                     nope=self.nope)
        keys = torch.cat([previous, kv_row.to(previous.dtype)], 0) if previous is not None else kv_row
        base = pos0 - (0 if previous is None else previous.shape[0])
        absolute = torch.arange(pos0, pos0 + tokens, device=pos.device)
        visible = (absolute + 1) // block
        window_start = (absolute + 1 - self.window).clamp(min=0) - base
        window_len = (absolute + 1).clamp(max=self.window)
        o = hca_attention(q.to(torch.bfloat16), keys.to(torch.bfloat16),
                          cache.compressed_rows((pos0 + tokens) // block).to(torch.bfloat16),
                          visible, window_start, self.sink,
                          # 64 heads a program (the default is 16): the same bits, and a key tile is loaded once for
                          # the query's heads -- 9.7 -> 6.0 ms for 2,048 rows with no pooled row, 82 -> 48 at 1,914
                          rope=self.rope, out_dtype=torch.float32, window_len=window_len, block_h=64)
        return self._tail(o, q_c, tokens, pos, inv, trace)

    def _step_fused(self, stage: dict, cache, tokens: int) -> bool:
        """Whether a staged row takes the fused step: one row, mid-block, the ring a full window, split projections."""
        return (_STEP_FUSED and tokens == 1 and stage.get("params") is not None and not stage.get("pool", True)
                and stage.get("block") is None and cache.rows.shape[0] == self.window
                and getattr(self.wo_b, "is_split", False) and self.vha.shape[1] >= 16)

    def _forward_step(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, cache, stage: dict) -> torch.Tensor:
        """``forward_cached``'s staged row with the glue folded away -- the same values in the same order.

        The projections read the fp32 row as its bf16 rounding (no cast launch); the row and the compressor's state go
        into the cache in one launch; the attention reads the ring where it lives, its window given by ``params`` (the
        step's position integers, ``ernie_hca.step_params``); the head mix and its rotation are one launch, and the
        gate's sigmoid and product ride ``wo_b``'s GEMV.
        """
        from freetoken.kernel.triton.ernie_hca import hca_attention_ring, hca_attention_split, hca_store
        from freetoken.kernel.triton.ernie_rows import vha_rotate

        params = stage["params"]
        q_c = _norm(self.wq_a(x), self.q_norm, self.eps)
        q = _hca_q(self.wq_b(q_c).view(1, self.heads, self.kv), pos, inv, self.nope, self.eps)
        kv_row = _hca_kv(self.wkv(x), self.kv_norm, pos, inv, self.nope, self.eps)
        hca_store(kv_row, self.compressor_kv(x), self.compressor_gate(x), self.compressor_ape, cache.rows,
                  cache.state.buffer, params)
        attend = (lambda *a, **k: hca_attention_split(*a, tiles=4, **k)) if _ATTN_SPLIT else hca_attention_ring
        o = attend(q, cache.rows, cache.compressed, params, self.sink, rope=self.rope, out_dtype=self.dtype)
        o = vha_rotate(o, self.vha, pos, inv, nope=self.nope)
        z = self.wo_a(o.view(1, self.groups, -1))
        return self.wo_b(z, gate=self.gate(q_c))

    def _tail(self, o, q_c, tokens, pos, inv, trace=None):
        """VHA, the inverse rope at the query's own position, the grouped ``wo_a`` and the gated ``wo_b``."""
        if trace is not None:
            trace["hca_o"] = o.detach()
        o = torch.einsum("hg,tgd->thd", self.vha, o.to(self.dtype))
        if _FUSED:
            from freetoken.kernel.triton.ernie_rows import norm_rotate

            o = norm_rotate(o, None, norm=False, pos=pos, inv=inv, nope=self.nope, inverse=True)
        else:
            o = rotate_tail(o, pos, inv, nope=self.nope, inverse=True)
        z = self.wo_a(o.reshape(tokens, self.groups, -1))
        gate = torch.sigmoid(self.gate(q_c))
        y = self.wo_b((z * gate).to(self.dtype))
        if trace is not None:
            trace["attn_out"] = y.detach()
        return y

    def __call__(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, trace: dict | None = None) -> torch.Tensor:
        return self.forward(x, pos, inv, trace)

class ServedDsaAttention:
    """One MLA-DSA layer's attention as the card runs it: packed projections, K4's kernel, bf16 tail.

    The indexer keeps the eager `select` for now (its projections are the file's BF16 tensors, so `PackedLinear` hands
    back plain matrices): a top-k kernel is a separate step, and at a 200-token context the selection is every
    candidate anyway. The absorbed query, the latent rows and the sink go through `kernel.triton.ernie_dsa`'s
    `dsa_attention`, whose pooled output is then mixed by VHA and the gated `wo`.
    """

    def __init__(self, args: Ernie55Args, index, layer: int, device: torch.device) -> None:
        self.args = args
        self.device = device
        self.dtype = torch.bfloat16
        prefix = f"blk.{layer}."
        self.wq_a = projection(index[prefix + "attn_q_a.weight"], device)
        self.wq_b = projection(index[prefix + "attn_q_b.weight"], device)
        self.wkv = projection(index[prefix + "attn_kv_a_mqa.weight"], device)
        self.wo = projection(index[prefix + "attn_output.weight"], device)
        self.gate = projection(index[prefix + "attn_gate.weight"], device)
        self.index_q_b = PackedLinear(index[prefix + "indexer.attn_q_b.weight"], device)
        self.index_k = PackedLinear(index[prefix + "indexer.attn_k.weight"], device)
        self.index_proj = PackedLinear(index[prefix + "indexer.proj.weight"], device)
        dense = lambda name, dtype=torch.bfloat16: dense_tensor(index[prefix + name], device, dtype)  # noqa: E731
        self.q_norm = dense("attn_q_a_norm.weight")
        self.kv_norm = dense("attn_kv_a_norm.weight")
        self.sink = dense("attn_sinks.weight", torch.float32)
        self.vha = dense("attn_vha.weight")
        self.kv_b_proj = dense("attn_k_b.weight") if "attn_k_b.weight" in index else None
        self.k_norm_w = dense("indexer.k_norm.weight")  # the indexer's LayerNorm with a bias, in the activation dtype
        self.k_norm_b = dense("indexer.k_norm.bias")
        self.heads = args.num_heads
        self.kv = args.kv_lora_rank
        self.nope = args.qk_nope_head_dim
        self.rope = args.qk_rope_head_dim
        self.v_dim = args.v_head_dim
        self.window = args.hca_sliding_window
        self.eps = args.norm_eps
        self.scale = (self.nope + self.rope) ** -0.5
        self.index_scale = (args.index_head_dim * args.index_n_heads) ** -0.5
        self.index_heads, self.index_dim = args.index_n_heads, args.index_head_dim
        self.flash = flash_router(_FLASHINDEXER, layer, device) if _FLASHINDEXER else None
        self._piece = False
        # the key's and the head weights' projections read the same row: one matrix, one GEMV at a decode step
        self.index_kw = (torch.cat([self.index_k.packed, self.index_proj.packed], 0).contiguous()
                         if not (self.index_k.is_packed or self.index_proj.is_packed or self.index_q_b.is_packed)
                         else None)
        # the kv_b pair, kept whole the way the file stores it (k_b [H, kv, nope], v_b [H, v, kv])
        self.k_b, self.v_b = self._kv_b(index, prefix)

    def _kv_b(self, index, prefix):
        """The fused `[heads * (nope + v), kv_lora]` module, split into `k_b` [H, kv, nope] and `v_b` [H, v, kv]."""
        names = [n for n in index if n.startswith(prefix + "attn_k_b") or n.startswith(prefix + "attn_v_b")]
        if len(names) == 2:  # the file's two tensors
            k_b = dense_tensor(index[prefix + "attn_k_b.weight"], self.device, self.dtype)
            v_b = dense_tensor(index[prefix + "attn_v_b.weight"], self.device, self.dtype)
            return k_b, v_b
        fused = dense_tensor(index[prefix + "attn_kv_b.weight"], self.device, self.dtype)
        block = fused.view(self.heads, self.nope + self.v_dim, self.kv)
        return block[:, : self.nope].transpose(1, 2).contiguous(), block[:, self.nope :].contiguous()

    def _rows(self, x, pos, inv, inv_index):
        """The layer's query and key rows: ``(q_c, q_nope, q_pe, kv_c, k_pe, q_i, k_i, logit_w)``.

        Shared by the whole-prefix path and the cached one, so the two cannot derive the rows differently.
        """
        from freetoken.models.ernie55.attention import Indexer, dsa_kv_parts, indexer_rows
        from freetoken.models.ernie55.ops import rope_gptj

        tokens = x.shape[0]
        heads, kv, dn, dr = self.heads, self.kv, self.nope, self.rope
        xb = x.to(self.dtype)
        q_c = _norm(self.wq_a(xb), self.q_norm, self.eps)
        kv_a = self.wkv(xb)
        kv_c, k_pe = dsa_kv_parts(kv_a, pos, inv, kv=kv, kv_norm=self.kv_norm, eps=self.eps)
        q = self.wq_b(q_c).view(tokens, heads, dn + dr)
        q_nope, q_pe = q[..., :dn], rope_gptj(q[..., dn:], pos, inv)
        # the indexer: BF16 projections, a LayerNorm with bias, the NeoX rope on the first rope dims -- the eager
        # arithmetic through the shared `indexer_rows`
        indexer = Indexer(self.args)
        q_i, k_i, logit_w = indexer_rows(
            xb, q_c, pos, inv_index, wq_b=self.index_q_b.packed, wk=self.index_k.packed,
            weights_proj=self.index_proj.packed, k_norm_w=self.k_norm_w, k_norm_b=self.k_norm_b,
            heads=indexer.heads, dim=indexer.dim, rope=dr, eps=self.eps,
        )
        return q_c, q_nope, q_pe, kv_c, k_pe, q_i, k_i, logit_w

    def _attend(self, q_nope, q_pe, selected, latent, window_start, window_len, tokens, trace=None,
                n_selected: torch.Tensor | None = None):
        """The absorbed MLA over ``selected ++ window`` through K4's kernel, then VHA / v_b / the gate / ``wo``.

        ``n_selected`` (and ``selected`` as a ``[T, topk]`` table) is the captured form: the table's width is fixed and
        the counts are device values, so a graph can hold it.
        """
        from freetoken.kernel.triton.ernie_dsa import dsa_attention

        heads = self.heads
        if n_selected is not None:
            sel, n_sel = selected.contiguous(), n_selected.contiguous()
        else:
            n_sel = torch.tensor([len(s) for s in selected], dtype=torch.int32, device=self.device)
            max_sel = max(max(int(n) for n in n_sel), 1)
            sel = torch.zeros(tokens, max_sel, dtype=torch.int32, device=self.device)
            for t, rows in enumerate(selected):
                sel[t, : len(rows)] = rows.to(self.device)
        absorbed = torch.einsum("thd,hld->thl", q_nope, self.k_b)
        query = torch.cat([absorbed, q_pe], -1).to(torch.bfloat16)
        one_row = _STEP_FUSED and tokens == 1 and n_selected is not None  # the captured step: the cheap launch
        pooled = dsa_attention(query, latent.to(torch.bfloat16), sel, n_sel, window_start, self.sink,
                               scale=self.scale, rope=self.rope, out_dtype=torch.float32, window_len=window_len,
                               **({"block_t": 16, "launch": (4, 1)} if one_row else {}))
        if trace is not None:
            trace["dsa_pooled"] = pooled.detach()
        out = torch.einsum("thl,hvl->thv", pooled.to(self.dtype), self.v_b)
        return torch.einsum("hg,tgd->thd", self.vha, out.to(self.dtype)).reshape(tokens, -1)

    def _tail(self, mixed, q_c, tokens, trace=None):
        gate = torch.sigmoid(self.gate(q_c))
        y = self.wo((mixed * gate).to(self.dtype))
        if trace is not None:
            trace["attn_out"] = y.detach()
        return y

    def forward(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, inv_index: torch.Tensor,
                trace: dict | None = None) -> torch.Tensor:
        from freetoken.models.ernie55.attention import select_rows

        tokens = x.shape[0]
        q_c, q_nope, q_pe, kv_c, k_pe, q_i, k_i, logit_w = self._rows(x, pos, inv, inv_index)
        selected = select_rows(q_i.float(), k_i.float(), logit_w.float(), window=self.window,
                               topk=self.args.index_topk)
        latent = torch.cat([kv_c, k_pe], -1).to(torch.bfloat16)
        window_start = (torch.arange(tokens, device=self.device) + 1 - self.window).clamp(min=0).to(torch.int32)
        mixed = self._attend(q_nope, q_pe, selected, latent, window_start, None, tokens, trace)
        return self._tail(mixed, q_c, tokens, trace)

    def forward_cached(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, inv_index: torch.Tensor,
                       cache, trace: dict | None = None, pos0: int | None = None,
                       stage: dict | None = None) -> torch.Tensor:
        """One chunk (or one decode token) against the DSA layer's slab: the rows are written first, then the query
        selects over the **whole history** the cache holds (at most ``index_topk`` rows older than the window, plus
        the window), so a decode step reads a bounded key set whatever the prefix's length (W7b). ``pos0`` is the first
        absolute position, for a caller that must not read it back off the tensor (a captured graph)."""
        from freetoken.models.ernie55.attention import select_rows

        from freetoken.models.ernie55.attention import select_rows_device

        tokens = x.shape[0]
        if stage is not None and self._step_fused(stage, cache, tokens):
            return self._forward_step(x, inv, inv_index, cache, stage)
        first = int(pos[0]) if pos0 is None else int(pos0)
        if stage is None and trace is None and 0 < _ATTN_ROWS < tokens:
            self._piece = True  # a chunk's last piece may be a lone row: it is still a prefill row (see self.flash)
            try:
                return torch.cat([self.forward_cached(x[lo : lo + _ATTN_ROWS], pos[lo : lo + _ATTN_ROWS], inv,
                                                      inv_index, cache, None, first + lo)
                                  for lo in range(0, tokens, _ATTN_ROWS)], 0)
            finally:
                self._piece = False
        positions = torch.arange(first, first + tokens, device=self.device)
        q_c, q_nope, q_pe, kv_c, k_pe, q_i, k_i, logit_w = self._rows(x, pos, inv, inv_index)
        if stage is not None:
            # the captured form: every position-derived value is a device value and the score reaches the whole slab,
            # so the shapes never change (the selection's bounds are device comparisons, see `select_rows_device`)
            first_dev = stage["pos"].view(1)
            cache.store(kv_c, k_pe, k_i, first_dev)
            latent = cache.latent
            if _FUSED and tokens == 1 and cache.index_keys.shape[0] % 64 == 0:
                from freetoken.kernel.triton.ernie_rows import indexer_scores

                scores = indexer_scores(q_i, cache.index_keys, logit_w, first_dev, window=self.window)
            else:
                dots = torch.einsum("thd,sd->tsh", q_i.float(), cache.index_keys.float())  # the index slab (128 wide)
                scores = torch.einsum("th,tsh->ts", logit_w.float(), torch.relu(dots))  # [1, capacity]
            selected, n_sel = select_rows_device(scores, first_dev, window=self.window,
                                                 topk=self.args.index_topk)
            window_start = (first_dev + 1 - self.window).clamp(min=0).to(torch.int32)
            window_len = (first_dev + 1).clamp(max=self.window).to(torch.int32)
            mixed = self._attend(q_nope, q_pe, selected, latent, window_start, window_len, tokens, trace,
                                 n_selected=n_sel)
            return self._tail(mixed, q_c, tokens, trace)
        cache.store(kv_c, k_pe, k_i, positions)
        total = first + tokens
        if self.flash is not None and (tokens > 1 or self._piece):  # a prefill chunk: the router's heads (a lone row is a decode step)
            from freetoken.models.ernie55.attention import flash_heads

            q_i, logit_w = flash_heads(x.to(self.dtype), q_i, logit_w, *self.flash, keep=_FLASH_HEADS)
        window_start = (positions + 1 - self.window).clamp(min=0).to(torch.int32)
        window_len = (positions + 1).clamp(max=self.window)
        if _DSA_TABLE:
            from freetoken.models.ernie55.attention import select_rows_table

            # the whole slab: the selection reads the rows a query may see (and a key bucket rounds that count up)
            selected, n_sel = select_rows_table(q_i, cache.index_keys, logit_w, window=self.window,
                                                topk=self.args.index_topk, positions=positions)
            mixed = self._attend(q_nope, q_pe, selected, cache.latent[:total], window_start, window_len, tokens,
                                 trace, n_selected=n_sel)
            return self._tail(mixed, q_c, tokens, trace)
        # the score tensor is [T, heads, S]: tile the key axis so a served prefill never lands it whole (8 MiB here)
        block_s = max(32, (8 << 20) // max(1, tokens * self.args.index_n_heads * 4))
        selected = select_rows(q_i.float(), cache.index_keys[:total], logit_w.float(), window=self.window,
                               topk=self.args.index_topk, positions=positions, block_s=block_s)
        mixed = self._attend(q_nope, q_pe, selected, cache.latent[:total], window_start, window_len, tokens, trace)
        return self._tail(mixed, q_c, tokens, trace)

    def _step_fused(self, stage: dict, cache, tokens: int) -> bool:
        """Whether a staged row takes the fused step: one row, split projections, a plain bf16 slab."""
        return (_STEP_FUSED and tokens == 1 and stage.get("params") is not None and self.index_kw is not None
                and getattr(self.wo, "is_split", False) and cache.index_keys.shape[0] % 64 == 0
                and cache.latent.dtype == torch.bfloat16 and not cache.slab.kv_format.quantized)

    def _forward_step(self, x: torch.Tensor, inv: torch.Tensor, inv_index: torch.Tensor, cache,
                      stage: dict) -> torch.Tensor:
        """``forward_cached``'s staged row with its glue folded into the kernels around it (~110 launches -> ~25).

        The latent row and the index key are normalized, rotated and stored by one launch each; the absorbed query
        (``k_b``) and the value projection (``v_b``) are one launch each instead of a batched GEMM with its permutes;
        the indexer's three projections are two GEMVs; the selection keeps ``topk``'s set in position order with the
        count read from ``params`` (``hca.dsa_step_params``); the gate rides ``wo``'s GEMV. The norms run in fp32 where
        the torch forms ran in the activation dtype, so a stored row can differ from the torch one by a bf16 ulp.
        """
        from freetoken.kernel.triton.ernie_dsa import (dsa_attention, dsa_attention_split, dsa_kv_store, dsa_query,
                                                       dsa_value, indexer_finish)
        from freetoken.kernel.triton.ernie_q8 import gemv
        from freetoken.kernel.triton.ernie_rows import indexer_scores, vha_rotate

        params, first = stage["params"], stage["pos"].view(1)
        q_c = _norm(self.wq_a(x), self.q_norm, self.eps)
        if os.environ.get("FREETOKEN_ERNIE_DSA_KV_TORCH") == "1":  # a check's arm: the latent row by the torch forms
            from freetoken.models.ernie55.attention import dsa_kv_parts

            kv_c, k_pe = dsa_kv_parts(self.wkv(x), first, inv, kv=self.kv, kv_norm=self.kv_norm, eps=self.eps)
            cache.slab.store_kv(kv_c.to(self.dtype), k_pe.to(self.dtype), first, cache.layer)
        else:
            dsa_kv_store(self.wkv(x), self.kv_norm, first, inv, cache.latent, eps=self.eps)
        query = dsa_query(self.wq_b(q_c).view(1, self.heads, self.nope + self.rope), self.k_b, first, inv)
        kw = gemv(x, self.index_kw, out_dtype=self.dtype, xround=x.dtype == torch.float32)
        q_raw = gemv(q_c, self.index_q_b.packed, out_dtype=self.dtype, tile=1024)
        q_i, logit_w = indexer_finish(kw, q_raw, self.k_norm_w, self.k_norm_b, first, inv_index, cache.index_keys,
                                      heads=self.index_heads, dim=self.index_dim, rope=self.rope,
                                      scale=self.index_scale, eps=self.eps)
        # the scores are -inf from the window on, so the rows `topk` keeps past the candidates are the -inf ones:
        # pushed last by the sort, and never read (the kernel stops at the count in `params`)
        scores = indexer_scores(q_i, cache.index_keys, logit_w, first, window=self.window)
        values, indices = torch.topk(scores, min(self.args.index_topk, scores.shape[1]), dim=-1)
        sel = torch.where(values > float("-inf"), indices, torch.iinfo(torch.int32).max).sort(dim=-1).values
        if _ATTN_SPLIT:
            pooled = dsa_attention_split(query, cache.latent, sel.to(torch.int32), params, self.sink,
                                         scale=self.scale, rope=self.rope, out_dtype=self.dtype, tiles=4,
                                         window=self.window)
        else:
            pooled = dsa_attention(query, cache.latent, sel.to(torch.int32), params[1:2], params[2:3], self.sink,
                                   scale=self.scale, rope=self.rope, out_dtype=self.dtype, window_len=params[3:4],
                                   block_t=16, launch=(4, 1))
        out = dsa_value(pooled, self.v_b)
        mixed = vha_rotate(out, self.vha, first, inv, nope=int(out.shape[-1]))  # no rotation: the mix alone
        return self.wo(mixed.view(1, -1), gate=self.gate(q_c))

    def __call__(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, inv_index: torch.Tensor,
                 trace: dict | None = None) -> torch.Tensor:
        return self.forward(x, pos, inv, inv_index, trace)


class ServedMhc:
    """One half-layer's mHC as the card runs it: three launches for the whole stage, all of it measured.

    The mixer's 24 dot products are K13's ``mixer`` kernel (the eager twin is ``mhc.mhc_mix_inputs``), the sigmoids
    and the 20-step Sinkhorn are K13's ``bookkeeping`` kernel (one program a token; the eager twin is
    ``mhc.mhc_mixes_from_inputs``), and the collapse is K3's kernel. W6 measured the torch version of the middle piece
    at **1.09-1.15 ms a half-layer**, in ~120 launches of the Sinkhorn alone; K13 replaced it, and the layer's stage
    table is the measurement.
    """

    def __init__(self, index, layer: int, half: str, device: torch.device, *, mult: int, eps: float, iters: int) -> None:
        prefix = f"blk.{layer}.hc_{half}_"
        self.fn = dense_tensor(index[prefix + "fn.weight"], device, torch.float32)
        self.base = dense_tensor(index[prefix + "base.weight"], device, torch.float32)
        self.scale = dense_tensor(index[prefix + "scale.weight"], device, torch.float32)
        self.mult, self.eps, self.iters = mult, eps, iters

    def pre(self, streams: torch.Tensor, trace: dict | None = None, prefix: str = "") -> tuple:
        """``(the half-layer's input, the post mix, the combination)``: the mixer, the bookkeeping and the collapse.

        Three launches (the mixer's GEMV, K13's bookkeeping kernel, K3's collapse) where the eager path needs ~140.
        """
        from freetoken.kernel.triton.ernie_mhc import bookkeeping, collapse, mixer

        # one row: 24 programs of one 16,384-long dot each instead of one program doing all 24
        mixes = float_gemv(streams.reshape(streams.shape[0], -1), self.fn, out_dtype=torch.float32,
                           rms_eps=self.eps, rows=1, tile=4096)
        if mixes is None:
            mixes = mixer(streams, self.fn, eps=self.eps)
        pre, post, mix = bookkeeping(mixes, self.base, self.scale, eps=self.eps, iters=self.iters)
        x_in = collapse(streams, pre)
        if trace is not None:
            trace[f"{prefix}mixes"] = mixes.detach()
            trace[f"{prefix}pre"] = pre.detach()
            trace[f"{prefix}post_mix"] = post.detach()
            trace[f"{prefix}comb"] = mix.detach()
            trace[f"{prefix}x_in"] = x_in.detach()
        return x_in, post, mix

    def post(self, streams: torch.Tensor, y: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        """The half-layer's output written into all four streams, one launch."""
        from freetoken.kernel.triton.ernie_mhc import mix_streams

        return mix_streams(streams, y, post, mix)


class ServedDenseMlp:
    """Layer 0's dense SiTU-GLU MLP with the file's Q8_0 projections read in place."""

    def __init__(self, args: Ernie55Args, index, layer: int, device: torch.device) -> None:
        prefix = f"blk.{layer}.ffn_"
        self.gate = projection(index[prefix + "gate.weight"], device)
        self.up = projection(index[prefix + "up.weight"], device)
        self.down = projection(index[prefix + "down.weight"], device)
        self.beta, self.linear_beta = args.situ_beta, args.situ_linear_beta

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if _FUSED:
            from freetoken.kernel.triton.ernie_rows import situ_glu as situ_rows

            return self.down(situ_rows(self.gate(x), self.up(x), self.beta, self.linear_beta, out_dtype=self.gate.dtype))
        act = situ_glu(self.gate(x).float(), self.up(x).float(), self.beta, self.linear_beta)
        return self.down(act.to(self.gate.dtype))


class ServedLayer:
    """One decoder layer as the card runs it: mHC (K3), the served attention (K1/K4), the FFN (packed dense or K2's MoE).

    ``streams`` is ``[T, hc_mult, hidden]`` in bf16 -- the served activation dtype -- and the layer returns it; the
    arithmetic is the eager block's, with the file's packed projections read in place and the two stream-width mHC
    passes as kernels. A routed layer needs its two expert banks (``gate_up``/``down`` from
    ``load_gguf_expert_banks`` and their ggml types), which the expert tier owns, not the block.
    """

    def __init__(
        self,
        args: Ernie55Args,
        index,
        layer: int,
        device: torch.device,
        *,
        declared=None,
        gate_up: torch.Tensor | None = None,
        down: torch.Tensor | None = None,
        gate_up_type: int | None = None,
        down_type: int | None = None,
        banks=None,
    ) -> None:
        self.args = args
        self.layer = layer
        self.device = device
        prefix = f"blk.{layer}."
        # the block-level norms stay fp32: 4 KiB each, and the served attention casts to bf16 anyway
        self.attn_norm = dense_tensor(index[prefix + "attn_norm.weight"], device, torch.float32)
        self.ffn_norm = dense_tensor(index[prefix + "ffn_norm.weight"], device, torch.float32)
        self.attn_hc = ServedMhc(index, layer, "attn", device, mult=args.hc_mult, eps=args.hc_eps,
                                 iters=args.hc_sinkhorn_iters)
        self.ffn_hc = ServedMhc(index, layer, "ffn", device, mult=args.hc_mult, eps=args.hc_eps,
                                iters=args.hc_sinkhorn_iters)
        self.hca = layer not in args.mla_dsa_layer_ids
        self.attn = (ServedHcaAttention(args, index, layer, device) if self.hca
                     else ServedDsaAttention(args, index, layer, device))
        self.dense_ffn = layer < args.first_k_dense_replace
        if self.dense_ffn:
            self.ffn = ServedDenseMlp(args, index, layer, device)
        else:
            if banks is None and (gate_up is None or down is None):
                raise ValueError(f"layer {layer} is a routed layer: its expert banks are the expert tier's (W2/K2)")
            if declared is None:
                from .gguf import state_dict_keys

                declared = state_dict_keys(args, index)
            # the MoE's own tensors under the block's names (the loader's map, so a fused name is handled once)
            ffn_prefix = f"model.layers.{layer}.ffn."
            # the MoE's Q8_0 projections stay at the file's size (q8.Q8Linear); the rest is small and fp32
            split = ("routed_down_proj.weight", "routed_up_proj.weight", "shared_experts.w1.weight",
                     "shared_experts.w3.weight", "shared_experts.w2.weight") if Q8_SPLIT else ()
            state = {
                key[len(ffn_prefix):]: (Q8Linear(index[declared[key][0]], device) if key[len(ffn_prefix):] in split
                                        else dense_tensor(index[declared[key][0]], device, torch.float32))
                for key in declared
                if key.startswith(ffn_prefix) and ".experts." not in key
            }
            self.ffn = GgmlLatentMoE(
                args, banks=banks, gate_up=gate_up, down=down, gate_up_type=gate_up_type, down_type=down_type,
                state=state, device=device,
            )
        # the same three tables the block builds: HCA's YaRN map and the two plain ones (§3-2)
        self.inv_rope = inv_freq_yarn(
            args.qk_rope_head_dim, args.compress_rope_theta, args.rope_factor, args.rope_original_context,
            args.rope_beta_fast, args.rope_beta_slow,
        ).to(device)
        self.inv_rope_plain = inv_freq_plain(args.qk_rope_head_dim, args.rope_theta).to(device)
        self.inv_rope_index = inv_freq_plain(args.qk_rope_head_dim, args.rope_theta).to(device)

    def forward(self, streams: torch.Tensor, pos: torch.Tensor | None = None, trace: dict | None = None,
                stage_hook=None) -> torch.Tensor:
        """The four streams through mHC -> attention -> mHC -> FFN -> mHC; ``stage_hook(name)`` marks each stage."""
        return self._run(streams, pos, trace, stage_hook, cache=None)

    def forward_cached(self, streams: torch.Tensor, pos: torch.Tensor, cache, trace: dict | None = None,
                       stage_hook=None) -> torch.Tensor:
        """The same layer against a KV cache (W7b): the attention reads the prefix's rows instead of re-deriving them."""
        return self._run(streams, pos, trace, stage_hook, cache=cache)

    # ---- K15: the layer as two captured halves, split at the expert tier's host-side select
    def cached_head(self, streams: torch.Tensor, pos: torch.Tensor, cache, pos0: int,
                    stage: dict | None = None, state: dict | None = None) -> None:
        """Graph A: mHC -> the cached attention -> mHC -> the FFN's norm -> the dense MLP, or the router.

        The half a CUDA graph can hold: nothing here touches the host. A routed layer leaves its router ids and weights
        and the FFN's input in ``state`` (``ids``/``weights``/``ffn_in``: capture-time buffers, which a replay writes),
        for ``cached_tail`` after the tier's select; a dense layer (layer 0) finishes its FFN here. ``stage`` is the
        captured form of the attention's cache write (``pos`` a device tensor, and the ``pool``/``block`` variant).
        ``state`` is **the caller's** dict, because two capture sets over one model (two server slots) must not share
        the buffers -- a layer that stored them itself would have them rebound by the second capture.
        """
        state = {} if state is None else state
        x_in, post, mix = self.attn_hc.pre(streams, None, "hc_attn_")
        normed = _norm(x_in, self.attn_norm, self.args.norm_eps)
        y = (self.attn.forward_cached(normed, pos, self.inv_rope, cache, None, pos0, stage) if self.hca else
             self.attn.forward_cached(normed, pos, self.inv_rope_plain, self.inv_rope_index, cache, None, pos0,
                                      stage))
        streams = self.attn_hc.post(streams, y, post, mix)
        x_in, post, mix = self.ffn_hc.pre(streams, None, "hc_ffn_")
        normed = _norm(x_in, self.ffn_norm, self.args.norm_eps)
        state["mid"], state["post"], state["mix"], state["ffn_in"] = streams, post, mix, normed
        if self.dense_ffn:
            state["dense_out"] = self.ffn(normed)
        else:
            state["ids"], state["weights"] = self.ffn.route(normed.float())
            if "partial" in state or _STEP_FUSED:  # the CPU pool reads the latent row between the two graphs
                state["latent"] = self.ffn.latent(normed)

    def cached_layer(self, streams: torch.Tensor, pos: torch.Tensor, cache, stage: dict, tier: dict | None) -> torch.Tensor:
        """The whole layer as ONE graph: no host step between the router and the experts.

        The tier's select happens on the card (``tier["lut"]``: this layer's expert -> slot row, kept by the pool), the
        CPU pool's routes are published and collected by the executor's two kernels (``tier["host"]``), and the
        router's ids land in ``tier["ids"]`` for the host's accounting after the step. A dense layer has no tier.
        """
        x_in, post, mix = self.attn_hc.pre(streams, None, "hc_attn_")
        normed = _norm(x_in, self.attn_norm, self.args.norm_eps)
        y = (self.attn.forward_cached(normed, pos, self.inv_rope, cache, None, 0, stage) if self.hca else
             self.attn.forward_cached(normed, pos, self.inv_rope_plain, self.inv_rope_index, cache, None, 0, stage))
        streams = self.attn_hc.post(streams, y, post, mix)
        x_in, post, mix = self.ffn_hc.pre(streams, None, "hc_ffn_")
        normed = _norm(x_in, self.ffn_norm, self.args.norm_eps)
        if self.dense_ffn:
            return self.ffn_hc.post(streams, self.ffn(normed), post, mix)
        _, weights, slots, cpu_ids = self.ffn.route(normed.float(), lut=tier["lut"], zero_slot=tier["zero"],
                                                    ids_out=tier["ids"])
        latent = self.ffn.latent(normed)
        if _STUB_CPU:  # a MEASUREMENT switch: the step's time with no route on the CPU pool (the answers are wrong)
            cpu_ids = torch.full_like(cpu_ids, -1)
        pending = tier["host"].publish(self.layer, latent, weights, cpu_ids)  # the pool starts on its routes here
        combined, shared = self.ffn.experts(normed, slots, weights, latent=latent)
        combined = tier["host"].merge(pending, combined)  # waits for the pool on the card, adds its partial
        return self.ffn_hc.post(streams, self.ffn.finish(combined, shared, None), post, mix)

    def cached_tail(self, remapped: torch.Tensor | None = None, state: dict | None = None) -> torch.Tensor:
        """Graph B: the experts from the tier's remapped ids (or layer 0's stored dense output), then the mHC post."""
        state = {} if state is None else state
        self.cached_experts(remapped, state)
        return self.cached_finish(state)

    def cached_experts(self, remapped: torch.Tensor | None, state: dict) -> None:
        """Graph B1: the resident routes and the shared expert, which need the remapped ids but not the CPU pool's
        sum -- so a step replays it between the pool's submit and its sync, and the two overlap."""
        if not self.dense_ffn:
            state["combined"], state["shared"] = self.ffn.experts(
                state["ffn_in"], remapped, state["weights"], latent=state.get("latent") if _STEP_FUSED else None)

    def cached_finish(self, state: dict) -> torch.Tensor:
        """Graph B2: the pool's partial sum added, the latent norm and up-projection, then the mHC post."""
        y = (state["dense_out"] if self.dense_ffn
             else self.ffn.finish(state["combined"], state["shared"], state.get("partial")))
        return self.ffn_hc.post(state["mid"], y, state["post"], state["mix"])

    def _run(self, streams: torch.Tensor, pos: torch.Tensor | None, trace: dict | None, stage_hook, *, cache):
        tokens = streams.shape[0]
        if pos is None:
            pos = torch.arange(tokens, dtype=torch.int64, device=streams.device)
        if cache is not None and not self.dense_ffn:
            begin = getattr(self.ffn.banks, "begin", None)
            if begin is not None:  # the tier may copy this layer's likely experts while its attention runs
                begin(tokens, self.hca)
        x_in, post, mix = self.attn_hc.pre(streams, trace, "hc_attn_")
        if stage_hook is not None:
            stage_hook("mhc_attn_pre")
        normed = _norm(x_in, self.attn_norm, self.args.norm_eps)
        if trace is not None:
            trace["attn_norm"] = normed.detach()
        if self.hca:
            y = (self.attn(normed, pos, self.inv_rope, trace) if cache is None
                 else self.attn.forward_cached(normed, pos, self.inv_rope, cache, trace))
        else:
            y = (self.attn(normed, pos, self.inv_rope_plain, self.inv_rope_index, trace) if cache is None
                 else self.attn.forward_cached(normed, pos, self.inv_rope_plain, self.inv_rope_index, cache, trace))
        if stage_hook is not None:
            stage_hook("attn")
        streams = self.attn_hc.post(streams, y, post, mix)
        if trace is not None:
            trace["attn_out"] = y.detach()
            trace["attn_streams"] = streams.detach()
        if stage_hook is not None:
            stage_hook("mhc_attn_post")

        x_in, post, mix = self.ffn_hc.pre(streams, trace, "hc_ffn_")
        if stage_hook is not None:
            stage_hook("mhc_ffn_pre")
        normed = _norm(x_in, self.ffn_norm, self.args.norm_eps)
        if trace is not None:
            trace["ffn_norm"] = normed.detach()
        if self.dense_ffn:
            y = self.ffn(normed)
        else:
            y, ids, weights = self.ffn.forward(normed)
            if trace is not None:
                trace["moe_ids"] = ids.detach()
                trace["moe_w"] = weights.detach()
        if stage_hook is not None:
            stage_hook("ffn")
        streams = self.ffn_hc.post(streams, y, post, mix)
        if trace is not None:
            trace["ffn_out"] = y.detach()
            trace["l_out"] = streams.detach()
        if stage_hook is not None:
            stage_hook("mhc_ffn_post")
        return streams

    def __call__(self, streams: torch.Tensor, pos: torch.Tensor | None = None, trace: dict | None = None,
                 stage_hook=None) -> torch.Tensor:
        return self.forward(streams, pos, trace, stage_hook)


__all__ = [
    "PackedLinear",
    "ServedDenseMlp",
    "ServedDsaAttention",
    "ServedHcaAttention",
    "ServedLayer",
    "ServedMhc",
    "dense_tensor",
    "packed_weight",
]
