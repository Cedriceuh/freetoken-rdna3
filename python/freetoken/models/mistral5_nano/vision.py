"""Mistral 5 Nano vision encoder: a ViT with 2-D rope over 14x14 patches, a 2x2 patch merger and a two-layer adapter.

Never split under tensor parallelism: rank 0 alone holds it and encodes, one image a call (engine._encode_item).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from freetoken.layers import BaseOP, LinearReplicated, OPList
from freetoken.models.weight_stream import BlockWeightStreamer

from .ops import Mistral5RMSNorm

if TYPE_CHECKING:
    from .args import Mistral5VisionConfig

# fixed in the reference, unlike the projector's norm, which takes the text model's
_NORM_EPS = 1e-5
# rows of patches the feed-forward takes at once: bounds its two [rows, intermediate] temporaries (48 MiB each)
_MLP_ROWS = 4096


def _rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    a, b = t[..., ::2].float(), t[..., 1::2].float()
    t[..., ::2], t[..., 1::2] = a * cos - b * sin, a * sin + b * cos


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor) -> None:
    """Rotates the (2i, 2i+1) pairs of q and k ``[S, heads, head_dim]`` in place, in fp32; ``cache`` rows are [cos | sin]."""
    S, _, head_dim = q.shape
    if q.is_cuda:
        from freetoken.kernel.triton.rope import apply_rope_with_cos_sin_cache_inplace

        positions = torch.arange(S, dtype=torch.int32, device=q.device)
        apply_rope_with_cos_sin_cache_inplace(positions, q.view(S, -1), k.view(S, -1), head_dim, cache, is_neox=False)
        return
    cos, sin = cache.unsqueeze(1).chunk(2, -1)
    _rotate(q, cos, sin)
    _rotate(k, cos, sin)


class VisionAttention(BaseOP):
    def __init__(self, vc: Mistral5VisionConfig):
        h = vc.hidden_size
        self.num_heads = vc.num_attention_heads
        self.wq = LinearReplicated(h, h, has_bias=False)
        self.wk = LinearReplicated(h, h, has_bias=False)
        self.wv = LinearReplicated(h, h, has_bias=False)
        self.wo = LinearReplicated(h, h, has_bias=False)

    def forward(self, x: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
        S = x.shape[0]
        q, k, v = (w.forward(x).view(S, self.num_heads, -1) for w in (self.wq, self.wk, self.wv))
        _apply_rope(q, k, cache)
        # every patch attends to the whole image
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v)
        return self.wo.forward(o[0].transpose(0, 1).reshape(S, -1))


class VisionFeedForward(BaseOP):
    def __init__(self, vc: Mistral5VisionConfig):
        self.w1 = LinearReplicated(vc.hidden_size, vc.intermediate_size, has_bias=False)
        self.w2 = LinearReplicated(vc.intermediate_size, vc.hidden_size, has_bias=False)
        self.w3 = LinearReplicated(vc.hidden_size, vc.intermediate_size, has_bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for lo in range(0, x.shape[0], _MLP_ROWS):
            rows = x[lo : lo + _MLP_ROWS]
            out[lo : lo + _MLP_ROWS] = self.w2.forward(F.silu(self.w1.forward(rows)).mul_(self.w3.forward(rows)))
        return out


class VisionBlock(BaseOP):
    def __init__(self, vc: Mistral5VisionConfig):
        self.attention_norm = Mistral5RMSNorm(vc.hidden_size, eps=_NORM_EPS)
        self.attention = VisionAttention(vc)
        self.ffn_norm = Mistral5RMSNorm(vc.hidden_size, eps=_NORM_EPS)
        self.feed_forward = VisionFeedForward(vc)

    def forward(self, x: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
        x = x + self.attention.forward(self.attention_norm.forward(x), cache)
        return x + self.feed_forward.forward(self.ffn_norm.forward(x))


class Mistral5Vision(BaseOP):
    """``[rows * cols, 3 * 14 * 14]`` patches in raster order -> ``[rows / 2 * cols / 2, text hidden]`` image tokens."""

    def __init__(self, vc: Mistral5VisionConfig, text_hidden: int, projector_eps: float):
        h = vc.hidden_size
        self.patch_embed = LinearReplicated(vc.num_channels * vc.patch_size**2, h, has_bias=False)
        self.ln_pre = Mistral5RMSNorm(h, eps=_NORM_EPS)
        self.blocks = OPList([VisionBlock(vc) for _ in range(vc.num_hidden_layers)])
        self.merger_norm = Mistral5RMSNorm(h, eps=projector_eps)
        self.merger = LinearReplicated(h * vc.spatial_merge_size**2, h, has_bias=False)
        self.adapter_in = LinearReplicated(h, text_hidden, has_bias=False)
        self.adapter_out = LinearReplicated(text_hidden, text_hidden, has_bias=False)
        self._vc = vc
        self._streamer: BlockWeightStreamer | None = None

    def place_weights(self, mode: str) -> None:
        """gpu: every tensor resident; host: the blocks in pinned RAM, streamed two at a time (the rest stays resident)."""
        if mode == "host" and self._streamer is None:
            self._streamer = BlockWeightStreamer(self.blocks.op_list, self.patch_embed.weight.device)
        elif mode == "gpu" and self._streamer is not None:
            self._streamer.unstream()
            self._streamer = None
        elif mode not in ("gpu", "host"):
            raise ValueError(f"unknown vision weight placement {mode!r}")

    def _rope_cache(self, rows: int, cols: int, device: torch.device) -> torch.Tensor:
        """[cos | sin] of every patch: the even frequencies turn with its row, the odd ones with its column."""
        dim = self._vc.hidden_size // self._vc.num_attention_heads
        freqs = 1.0 / (self._vc.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        row = torch.arange(rows, dtype=torch.float32, device=device).repeat_interleave(cols)
        col = torch.arange(cols, dtype=torch.float32, device=device).repeat(rows)
        angles = torch.cat((torch.outer(row, freqs[::2]), torch.outer(col, freqs[1::2])), dim=-1)
        return torch.cat((angles.cos(), angles.sin()), dim=-1)

    @torch.inference_mode()
    def forward(self, patches: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        weight, m = self.patch_embed.weight, self._vc.spatial_merge_size
        x = self.ln_pre.forward(self.patch_embed.forward(patches.to(device=weight.device, dtype=weight.dtype)))
        cache = self._rope_cache(rows, cols, x.device)
        blocks = self.blocks.op_list
        for _, block in enumerate(blocks) if self._streamer is None else self._streamer.blocks(blocks):
            x = block.forward(x, cache)
        x = self.merger_norm.forward(x)
        # one row per 2x2 block, the four patches interleaved channel by channel (F.unfold's order)
        x = x.view(rows // m, m, cols // m, m, -1).permute(0, 2, 4, 1, 3).reshape(rows * cols // m**2, -1)
        return self.adapter_out.forward(F.gelu(self.adapter_in.forward(self.merger.forward(x)), approximate="tanh"))


__all__ = ["Mistral5Vision"]
