"""Qwen VL vision tower: full-attention ViT blocks and a 2x2 patch merger; DeepStack taps ride along as extra output columns.

Never sharded under tensor parallelism, like every other tower in tree: a rank holds the whole tower (~0.9 GB bf16
for Qwen3.8) or none (qwen4_exp builds it on rank 0 only), and no encode step all-reduces.
"""

from __future__ import annotations

import math
import os
from itertools import groupby
from typing import TYPE_CHECKING, List, Sequence

import torch
import torch.nn.functional as F
from torch._C._nn import gelu_  # in place: the bits of F.gelu, half its traffic
from freetoken.distributed.impl import NO_RCCL
from freetoken.layers import BaseOP, LinearReplicated, OPList
from freetoken.layers.quantization import without_online
from freetoken.utils import init_logger

from freetoken.models.weight_stream import BlockWeightStreamer

if TYPE_CHECKING:
    from freetoken.layers.quantization import QuantConfig
    from freetoken.message import MMItem
    from .config import VisionConfig

logger = init_logger(__name__)


class VisionLayerNorm(BaseOP):
    def __init__(self, size: int, eps: float = 1e-6):
        self.weight = torch.empty(size)
        self.bias = torch.empty(size)
        self._size = size
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self._size,), self.weight, self.bias, self._eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, head_dim: int
) -> None:
    """In-place 2D rope through the NeoX text kernel: the [c,c]/[s,s] layout is the half-rotation layout and positions index per-token cache rows."""
    S = q.shape[0]
    try:
        from freetoken.kernel.triton.rope import apply_rope_with_cos_sin_cache_inplace

        apply_rope_with_cos_sin_cache_inplace(
            positions, q.view(S, -1), k.view(S, -1), head_dim, cache, is_neox=True
        )
        return
    except ImportError:
        # only a missing triton falls back; a CUDA error must not re-run eager on a half-rotated q/k
        logger.warning_once("vision rope triton kernel unavailable; using eager")
    half = cache.shape[1] // 2
    cos = torch.cat((cache[:, :half], cache[:, :half]), dim=-1).unsqueeze(-2)
    sin = torch.cat((cache[:, half:], cache[:, half:]), dim=-1).unsqueeze(-2)
    q.copy_((q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype))
    k.copy_((k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype))


class VisionAttention(BaseOP):
    # the tower stays whole on every rank under --tp: each rank encodes the images it serves
    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = ""):
        self.num_heads = vc.num_heads
        self.head_dim = vc.hidden_size // vc.num_heads
        h = vc.hidden_size
        self.qkv = LinearReplicated(
            h, 3 * h, has_bias=True, output_sizes=[h, h, h], quant_config=quant_config, prefix=f"{prefix}.qkv",
        )
        self.proj = LinearReplicated(h, h, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.proj")

    def attend(
        self, qkv: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        """Rope + bidirectional attention within each image on the fused qkv projection; returns [S, heads * head_dim]."""
        S = qkv.shape[0]
        # q/k/v stay views into the fused projection: the rope kernel takes strides, SDPA needs only head_dim contiguous
        q, k, v = qkv.view(S, 3, self.num_heads, self.head_dim).unbind(1)
        _apply_vision_rope(q, k, cache, positions, self.head_dim)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        # bidirectional attention within each image; images never attend across. A run of images of one size is one call
        outs = []
        lo = 0
        for n, run in groupby(lengths):
            b = len(list(run))
            qs, ks, vs = (
                t[:, :, lo : lo + b * n].view(self.num_heads, b, n, self.head_dim).transpose(0, 1) if b > 1
                else t[:, :, lo : lo + n]
                for t in (q, k, v)
            )
            o = F.scaled_dot_product_attention(qs, ks, vs)
            outs.append(o.transpose(1, 2).reshape(b * n, -1))
            lo += b * n
        return outs[0] if len(outs) == 1 else torch.cat(outs)


class VisionMLP(BaseOP):
    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = ""):
        self.linear_fc1 = LinearReplicated(
            vc.hidden_size, vc.intermediate_size, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc1"
        )
        self.linear_fc2 = LinearReplicated(
            vc.intermediate_size, vc.hidden_size, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc2"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= _MLP_ROWS:
            return self.linear_fc2.forward(gelu_(self.linear_fc1.forward(x), approximate="tanh"))
        # per-token op: row chunks bound the two [rows, intermediate] temporaries while the GEMMs stay large
        out = torch.empty_like(x)
        for lo in range(0, x.shape[0], _MLP_ROWS):
            rows = x[lo : lo + _MLP_ROWS]
            out[lo : lo + _MLP_ROWS] = self.linear_fc2.forward(gelu_(self.linear_fc1.forward(rows), approximate="tanh"))
        return out


# 4096 rows x 4304 x bf16 = 34 MiB per temporary while the GEMM still fills the GPU
# FREETOKEN_VIT_MLP_ROWS=0 disables the chunking; cuBLAS may round a row chunk one bf16 ulp differently from the whole image
_MLP_ROWS = int(os.environ.get("FREETOKEN_VIT_MLP_ROWS", 4096)) or 1 << 62
_PACKED_ROWS = 16384  # the packed path's bound, whole tiles of 16 rows: a group of pictures stays whole (1 % of decider-4b's time)
# 16384 rows x 1152 x fp32 = 72 MiB per interpolation temporary
_POS_ROWS = 16384
# FREETOKEN_VIT_GROUP=N (default 0: an image at a time): the images of one prefill chunk go through the tower together, up to
# N patches a pass. Other GEMM shapes, so other bf16 roundings, as far from an fp32 tower as an image at a time
_GROUP_PATCHES = int(os.environ.get("FREETOKEN_VIT_GROUP", "0"))
# FREETOKEN_VIT_SPLIT=1 (default 0; two cards, with FREETOKEN_VIT_GROUP): every rank holds the tower and encodes its share of a
# chunk's images, from this many patches on (below, the exchange costs what the second card saves)
SPLIT = os.environ.get("FREETOKEN_VIT_SPLIT", "0") == "1" and _GROUP_PATCHES > 0 and not NO_RCCL
_SPLIT_PATCHES = 1024
# most patches whose position tables stay cached in group mode: 2.1 KiB a patch at hidden 1024
_TABLE_PATCHES = 32768


class VisionBlock(BaseOP):
    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = ""):
        self.norm1 = VisionLayerNorm(vc.hidden_size)
        self.norm2 = VisionLayerNorm(vc.hidden_size)
        self.attn = VisionAttention(vc, quant_config=quant_config, prefix=f"{prefix}.attn")
        self.mlp = VisionMLP(vc, quant_config=quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        x = x + self._attention(x, cache, positions, lengths)
        return x + self.mlp.forward(self.norm2.forward(x))

    def _attention(
        self, x: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        # each temporary dies inside the next call: norm out in the qkv GEMM, qkv in attention, its output in proj
        o = self.attn.attend(self.attn.qkv.forward(self.norm1.forward(x)), cache, positions, lengths)
        return self.attn.proj.forward(o)

    @property
    def _packed_layers(self) -> tuple[LinearReplicated, ...]:
        return self.attn.qkv, self.attn.proj, self.mlp.linear_fc1

    def _forward_packed(
        self, h: torch.Tensor | None, x: torch.Tensor, rope: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        """``forward`` with ``_packed_layers`` packed: h, what the block before adds to x, joins it in place; returns this block's."""
        from freetoken.kernel import packed_gemm as pg, vit_packed

        qkv, proj, fc1 = self._packed_layers
        o = vit_packed.attention(pg.fold(h, x, self.norm1.weight, self.norm1.bias, self.norm1._eps), qkv.weight, qkv.bias, rope, lengths)
        h = pg.product(o, proj.weight, proj.bias, x.shape[0])
        o = pg.fold(h, x, self.norm2.weight, self.norm2.bias, self.norm2._eps)
        for lo in range(0, x.shape[0], _PACKED_ROWS):
            out = h[lo : lo + _PACKED_ROWS]
            out.copy_(self.mlp.linear_fc2.forward(pg.product(o[lo : lo + _PACKED_ROWS], fc1.weight, fc1.bias, out.shape[0], gelu=True)))
        return h


class _Conv3dParams(BaseOP):
    def __init__(self, out_ch: int, shape: tuple):
        self.weight = torch.empty(out_ch, *shape)
        self.bias = torch.empty(out_ch)

    forward = None


class _EmbeddingParams(BaseOP):
    def __init__(self, rows: int, dim: int):
        self.weight = torch.empty(rows, dim)

    forward = None


class VisionConv3dPatchEmbed(BaseOP):
    """Kept as a real Conv3d (kernel == stride): an equivalent unfolded matmul rounds differently."""

    def __init__(self, vc: VisionConfig):
        self._shape = (vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size)
        self.proj = _Conv3dParams(vc.hidden_size, self._shape)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.view(-1, *self._shape).to(self.proj.weight.dtype)
        out = F.conv3d(x, self.proj.weight, self.proj.bias, stride=self._shape[1:])
        return out.view(x.shape[0], -1)

    def forward_linear(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """The matmul: MIOpen builds a kernel for every new patch count (seconds), and groups bring one a pass."""
        w = self.proj.weight
        return F.linear(pixel_values.to(w.dtype), w.view(w.shape[0], -1), self.proj.bias)


class VisionPatchMerger(BaseOP):
    def __init__(
        self,
        vc: VisionConfig,
        use_postshuffle_norm: bool = False,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        merged = vc.hidden_size * vc.spatial_merge_size**2
        # the DeepStack mergers normalize the 2x2-merged vector, the final merger each patch
        self.norm = VisionLayerNorm(merged if use_postshuffle_norm else vc.hidden_size)
        self.linear_fc1 = LinearReplicated(
            merged, merged, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc1"
        )
        self.linear_fc2 = LinearReplicated(
            merged, vc.out_hidden_size, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc2"
        )
        self._merged = merged
        self._postshuffle_norm = use_postshuffle_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._postshuffle_norm:
            x = self.norm.forward(x.view(-1, self._merged))
        else:
            x = self.norm.forward(x).view(-1, self._merged)
        return self.linear_fc2.forward(F.gelu(self.linear_fc1.forward(x)))


class Qwen3VLVisionModel(BaseOP):
    """Pixels -> per-image soft tokens [sum(h*w)/merge^2, out_hidden x (1 + DeepStack levels)].

    Columns past out_hidden are the DeepStack side features in deepstack_visual_indexes order.
    """

    # FREETOKEN_VIT_WMMA=1 (default 0): the blocks on gfx11's matrix cores (kernel/vit_packed.py), three of their weights packed
    # in place at the first image
    matrix_cores = os.environ.get("FREETOKEN_VIT_WMMA", "0") == "1"

    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = "visual"):
        # the blocks stream to the GPU in one shared layout, which entropy-sized online buffers break
        quant_config = without_online(quant_config)
        self.patch_embed = VisionConv3dPatchEmbed(vc)
        self.pos_embed = _EmbeddingParams(vc.num_position_embeddings, vc.hidden_size)
        self.blocks = OPList(
            [VisionBlock(vc, quant_config=quant_config, prefix=f"{prefix}.blocks.{i}") for i in range(vc.depth)]
        )
        self.merger = VisionPatchMerger(vc, quant_config=quant_config, prefix=f"{prefix}.merger")
        self.deepstack_merger_list = OPList(
            [
                VisionPatchMerger(
                    vc, use_postshuffle_norm=True, quant_config=quant_config, prefix=f"{prefix}.deepstack_merger_list.{k}"
                )
                for k in range(len(vc.deepstack_visual_indexes))
            ]
        )
        self._vc = vc
        self.out_width = vc.out_hidden_size * (1 + len(vc.deepstack_visual_indexes))
        self._num_grid_per_side = int(vc.num_position_embeddings**0.5)
        self._inv_dim = (vc.hidden_size // vc.num_heads) // 2
        self._inv_freq: torch.Tensor | None = None
        self._streamer: BlockWeightStreamer | None = None
        self.group_patches = _GROUP_PATCHES
        self._tables: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._packed = False

    def _takes_packed(self) -> bool:
        vc = self._vc
        if self._packed or not self.matrix_cores:
            return self.matrix_cores
        if vc.deepstack_visual_indexes or vc.hidden_size // vc.num_heads not in (64, 72) or vc.intermediate_size % 16:
            return False
        from freetoken.kernel import packed_gemm

        weights = [m.weight for blk in self.blocks.op_list for m in blk._packed_layers]
        return (packed_gemm.available() and vc.hidden_size in packed_gemm.LAYER_NORM_WIDTHS
                and all(w.dtype is torch.bfloat16 for w in weights))

    def _pack(self, on: bool) -> None:
        if on == self._packed:
            return
        from freetoken.kernel.packed_gemm import pack, unpack
        from freetoken.kernel.vit_packed import output_order

        if streamed := self._streamer is not None:
            self._unstream()
        order = output_order(self._vc.num_heads, self._vc.hidden_size // self._vc.num_heads).to(self.pos_embed.weight.device)
        order = order if on else order.argsort()
        for blk in self.blocks.op_list:
            qkv = blk.attn.qkv
            if on:
                qkv.weight.copy_(qkv.weight[order])
            for m in blk._packed_layers:
                m.weight.copy_((pack if on else unpack)(m.weight))
            if not on:
                qkv.weight.copy_(qkv.weight[order])
            qkv.bias.copy_(qkv.bias[order])
        self._packed = on
        if streamed:
            self._streamer = BlockWeightStreamer(self.blocks.op_list, self.pos_embed.weight.device)

    def _unstream(self) -> None:
        self._streamer.unstream()
        self._streamer = None

    def place_weights(self, mode: str) -> None:
        """gpu: every tensor resident; host: block tensors in pinned banks streamed two blocks at a time (mergers and embeddings stay resident)."""
        if mode == "host" and self._streamer is None:
            if self._takes_packed():
                self._pack(True)  # here rather than at the first image, which would bring every block back
            self._streamer = BlockWeightStreamer(self.blocks.op_list, self.pos_embed.weight.device)
        elif mode == "gpu" and self._streamer is not None:
            self._unstream()
        elif mode not in ("gpu", "host"):
            raise ValueError(f"unknown vision weight placement {mode!r}")

    def _blocks(self):
        if self._streamer is None:
            return enumerate(self.blocks.op_list)
        return self._streamer.blocks(self.blocks.op_list)

    def pixels(self, *items: MMItem) -> torch.Tensor:
        """The images' patches on the device: normalized values as they are, bytes through the processor's levels, in every frame."""
        x = items[0].feature if len(items) == 1 else torch.cat([i.feature for i in items])
        x = x.to(self.pos_embed.weight.device, non_blocking=True)
        if x.dtype != torch.uint8:
            return x
        vc = self._vc
        x, levels = x.view(x.shape[0], vc.in_channels, -1), items[0].levels.to(x.device, non_blocking=True)
        out = levels.new_empty(x.shape[0], vc.in_channels, vc.temporal_patch_size, x.shape[2])
        for c in range(vc.in_channels):
            out[:, c] = levels[c].index_select(0, x[:, c].flatten().int()).view(x.shape[0], 1, -1)
        return out.flatten(1)

    def _add_pos_embed(self, x: torch.Tensor, grid: torch.Tensor) -> None:
        """x += bilinear resample of the position table, in row chunks so the fp32 temporaries stay small."""
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights

        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid,
            num_grid_per_side=self._num_grid_per_side,
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=self._vc.spatial_merge_size,
        )
        table = self.pos_embed.weight
        for lo in range(0, x.shape[0], _POS_ROWS):
            idx, w = interp_idx[lo : lo + _POS_ROWS], interp_w[lo : lo + _POS_ROWS]
            # one corner at a time, multiply then add: the same per-element arithmetic as the fused [S, 4, hidden] .sum(1)
            acc = F.embedding(idx[:, 0], table).float() * w[:, 0, None]
            for k in range(1, idx.shape[1]):
                acc += F.embedding(idx[:, k], table).float() * w[:, k, None]
            x[lo : lo + _POS_ROWS].add_(acc.to(x.dtype))

    def _rope_table(self, grid: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        from transformers.vision_utils import get_vision_position_ids

        if self._inv_freq is None or self._inv_freq.device != device:
            # built lazily: the model itself is constructed on the meta device
            # kept in the model dtype (bf16) on purpose; fp32 here would change the rope numerics
            inv_dim = self._inv_dim
            self._inv_freq = (
                1.0 / (10000.0 ** (torch.arange(0, inv_dim, 2, dtype=torch.float32, device=device) / inv_dim))
            ).to(self.pos_embed.weight.dtype)
        pos_ids = get_vision_position_ids(grid, self._vc.spatial_merge_size)
        # long * bf16 -> bf16 freqs on purpose; fp32 freqs would round differently
        freqs = (pos_ids.unsqueeze(-1) * self._inv_freq).flatten(1)  # [S, head_dim/2]
        # per-token rope rows [cos | sin] consumed by the NeoX kernel via positions=arange
        cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.float32).contiguous()
        positions = torch.arange(pos_ids.shape[0], dtype=torch.int32, device=device)
        return cache, positions

    def _grid_tables(self, grid: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """(resampled position embedding, rope rows) of one image grid, kept: the same bits as computing them per image."""
        if (tables := self._tables.get(grid)) is None:
            table = self.pos_embed.weight
            one = torch.tensor([grid], dtype=torch.long, device=table.device)
            pos = torch.zeros((grid[0] * grid[1] * grid[2], table.shape[1]), dtype=table.dtype, device=table.device)
            self._add_pos_embed(pos, one)
            tables = (pos, self._rope_table(one, table.device)[0])
            if sum(p.shape[0] for p, _ in self._tables.values()) + pos.shape[0] > _TABLE_PATCHES:
                self._tables.clear()
            self._tables[grid] = tables
        return tables

    def _embed_group(self, pixel_values: torch.Tensor, grid_thw: List[List[int]]) -> tuple[torch.Tensor, tuple]:
        """``_embed`` over several still images, their position tables from the cache."""
        x = self.patch_embed.forward_linear(pixel_values.to(self.pos_embed.weight.device))
        tables = [self._grid_tables(tuple(g)) for g in grid_thw]
        x += torch.cat([pos for pos, _ in tables])
        positions = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)
        return x, (torch.cat([rope for _, rope in tables]), positions, [pos.shape[0] for pos, _ in tables])

    def _embed(self, pixel_values: torch.Tensor, grid_thw: List[List[int]]) -> tuple[torch.Tensor, tuple]:
        """Patch embeddings with the position table added, and the attention inputs every block takes."""
        from transformers.vision_utils import get_vision_cu_seqlens

        if self.group_patches and all(g[0] == 1 for g in grid_thw):
            return self._embed_group(pixel_values, grid_thw)

        device = self.pos_embed.weight.device
        grid = torch.tensor(grid_thw, dtype=torch.long, device=device)
        x = self.patch_embed.forward(pixel_values.to(device))
        self._add_pos_embed(x, grid)
        cache, positions = self._rope_table(grid, device)
        return x, (cache, positions, torch.diff(get_vision_cu_seqlens(grid)).tolist())

    def _encode(
        self, pixel_values: torch.Tensor, grid_thw: List[List[int]], groups: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Pixels through the patch embedding and the block stack; with ``groups`` each DeepStack tap's merged feature is copied into groups[1 + k]."""
        taps = self._vc.deepstack_visual_indexes
        x, attn = self._embed(pixel_values, grid_thw)
        if self._takes_packed():
            self._pack(True)
            h = None
            for _, blk in self._blocks():
                h = blk._forward_packed(h, x, attn[0], attn[2])
            return x.add_(h)
        self._pack(False)
        for i, blk in self._blocks():
            x = blk.forward(x, *attn)
            if groups is not None and i in taps:
                k = taps.index(i)
                groups[1 + k].copy_(self.deepstack_merger_list.op_list[k].forward(x), non_blocking=True)
        return x

    @staticmethod
    def _unpark(groups: torch.Tensor, device: torch.device) -> torch.Tensor:
        """[rows, n * width] on the device from host slabs [n, rows, width]; group k fills columns k*width:(k+1)*width."""
        n, rows, width = groups.shape
        out = torch.empty(rows, n * width, dtype=groups.dtype, device=device)
        for k in range(n):
            out[:, k * width : (k + 1) * width].copy_(groups[k], non_blocking=True)
        return out

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, grid_thw: List[List[int]]) -> torch.Tensor:
        """Soft tokens [rows, width x (1 + taps)], rows = sum(h*w) / merge^2: the merger's columns first, then one DeepStack tap per range.

        Same numbers as ``forward_naive`` (FREETOKEN_VIT_WMMA: other roundings).
        """
        vc = self._vc
        taps = vc.deepstack_visual_indexes
        if not taps:
            return self.merger.forward(self._encode(pixel_values, grid_thw))
        # the merger outputs leave the GPU as they are produced and come back after the last block, so only the block working set is resident while the blocks run
        rows = pixel_values.shape[0] // vc.spatial_merge_size**2
        groups = torch.empty(
            (1 + len(taps), rows, vc.out_hidden_size), dtype=self.pos_embed.weight.dtype, device="cpu",
            pin_memory=torch.cuda.is_available(),
        )
        x = self._encode(pixel_values, grid_thw, groups)
        groups[0].copy_(self.merger.forward(x), non_blocking=True)
        del x
        return self._unpark(groups, self.pos_embed.weight.device)

    @torch.inference_mode()
    def forward_naive(self, pixel_values: torch.Tensor, grid_thw: List[List[int]]) -> torch.Tensor:
        """Reference forward, written the plain way: the block stack, then the merger outputs side by side."""
        self._pack(False)
        taps = self._vc.deepstack_visual_indexes
        x, attn = self._embed(pixel_values, grid_thw)
        features = []
        for i, blk in self._blocks():
            x = blk.forward(x, *attn)
            if i in taps:
                features.append(self.deepstack_merger_list.op_list[taps.index(i)].forward(x))
        return torch.cat([self.merger.forward(x)] + features, dim=1)


class QwenVLVisionMixin:
    """The engine hooks of a wrapper that owns a Qwen VL tower as ``self.visual``."""

    visual: Qwen3VLVisionModel

    def place_encoder_weights(self, mode: str) -> None:
        if hasattr(self, "visual"):  # a TP rank other than 0 may hold no tower (qwen4_exp)
            self.visual.place_weights(mode)

    def encode(self, item: MMItem) -> torch.Tensor:
        return self.visual.forward(self.visual.pixels(item), [item.grid_thw])

    @property
    def group_patches(self) -> int:
        return self.visual.group_patches if hasattr(self, "visual") else _GROUP_PATCHES

    def image_groups(self, items: List[MMItem]) -> List[List[MMItem]]:
        """FREETOKEN_VIT_GROUP: ``items`` as the tower takes them, as many images a pass as its patches hold (at least one), images
        of one size next to each other. Every rank finds the same groups, tower or not."""
        groups: List[List[MMItem]] = []
        rows = 0
        for item in sorted(items, key=lambda i: tuple(i.grid_thw)):
            patches = math.prod(item.grid_thw)
            if not groups or rows + patches > self.group_patches:
                groups.append([])
                rows = 0
            groups[-1].append(item)
            rows += patches
        return groups

    def image_shares(self, items: List[MMItem], ranks: int) -> List[tuple[int, List[MMItem]]]:
        """[(rank, images of one pass)]: every image on rank 0, or with FREETOKEN_VIT_SPLIT as many patches on each rank."""
        patches = [math.prod(i.grid_thw) for i in items]
        if not SPLIT or len(items) < 2 or sum(patches) < _SPLIT_PATCHES:
            return [(0, group) for group in self.image_groups(items)]
        shares: List[List[MMItem]] = [[] for _ in range(ranks)]
        load = [0] * ranks
        for n in sorted(range(len(items)), key=lambda n: -patches[n]):
            rank = load.index(min(load))
            shares[rank].append(items[n])
            load[rank] += patches[n]
        return [(rank, group) for rank, share in enumerate(shares) for group in self.image_groups(share)]

    def encode_group(self, items: Sequence[MMItem]) -> torch.Tensor:
        """The rows of several images, one image after the other."""
        return self.visual.forward(self.visual.pixels(*items), [list(i.grid_thw) for i in items])


__all__ = ["Qwen3VLVisionModel", "QwenVLVisionMixin"]
