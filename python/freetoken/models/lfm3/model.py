"""LiquidAI LFM3 text backbone as served for d1 decision requests (one forward, no cache).

Weights keep the GGUF's packed Q8_0 rows and go through FreeToken's ggml.mul_mat kernels; norms,
short-conv kernels and the embedding table are small enough to keep dense (fp32, like llama.cpp's
f32 activations around ggml_mul_mat).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from freetoken.kernel import ggml
from freetoken.layers.quantization.ggml_types import float_dtype, pad_rows, row_bytes
from freetoken.models.gguf.reader import gguf_tensor_index, load_gguf_metadata
from freetoken.models.gguf.tensors import dequantized_tensor


def _packed_weight(info, device: torch.device) -> torch.Tensor:
    dtype_file = float_dtype(info.ggml_type)
    if dtype_file is not None:
        return torch.from_numpy(info.data()).view(dtype_file).view(*reversed(info.ne)).to(device)
    rows, k = info.ne[1], info.ne[0]
    row = row_bytes(info.ggml_type, k)
    tail = pad_rows(info.ggml_type, k)
    flat = torch.empty(rows + tail, row, dtype=torch.uint8, device=device)
    flat[rows:].zero_()
    flat[:rows].copy_(torch.from_numpy(info.data()).view(rows, row))
    return flat[:rows]


class PackedLinear:
    def __init__(self, info, device: torch.device) -> None:
        self.k = info.ne[0]
        self.out_features = info.ne[1]
        self.qtype = int(info.ggml_type)
        self.packed = _packed_weight(info, device)
        self.is_packed = self.packed.dtype == torch.uint8

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_packed:
            return ggml.mul_mat(self.packed, self.qtype, x.float())
        return x.float() @ self.packed.float().T


def _dense(info, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    return dequantized_tensor(info).to(device=device, dtype=dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps)


class Lfm3TextModel:
    def __init__(self, model_path: str, device: torch.device, metadata: dict | None = None) -> None:
        self.device = device
        self.meta = metadata or load_gguf_metadata(model_path)
        meta = self.meta
        self.n_layer = int(meta["lfm3.block_count"])
        self.n_embd = int(meta["lfm3.embedding_length"])
        self.n_ff = int(meta["lfm3.feed_forward_length"])
        self.n_head = int(meta["lfm3.attention.head_count"])
        self.head_dim = int(meta.get("lfm3.attention.key_length", meta.get("lfm3.rope.dimension_count", 128)))
        self.n_vocab = int(self.meta.get("lfm3.vocab_size", 0) or len(meta["tokenizer.ggml.tokens"]))
        self.eps = float(meta["lfm3.attention.layer_norm_rms_epsilon"])
        self.head_count_kv = [int(v) for v in meta["lfm3.attention.head_count_kv"]]
        self.swa_pattern = [bool(v) for v in meta["lfm3.attention.sliding_window_pattern"]]
        self.n_swa = int(meta["lfm3.attention.sliding_window"])
        self.n_conv = int(meta["lfm3.shortconv.l_cache"])
        self.rope_base = float(meta["lfm3.rope.freq_base"])
        self.rope_base_swa = float(meta["lfm3.rope.freq_base_swa"])
        self.rope_freqs = None
        self.dtype = torch.float32

        index = gguf_tensor_index(model_path)
        d = device
        emb_info = index["token_embd.weight"]
        self.emb_packed = _packed_weight(emb_info, d)
        self.emb_qtype = int(emb_info.ggml_type)
        self.output_norm = _dense(index["output_norm.weight"], d)
        if "rope_freqs.weight" in index:
            self.rope_freqs = _dense(index["rope_freqs.weight"], d)
        self.layers = []
        for il in range(self.n_layer):
            p = f"blk.{il}."
            layer = {
                "attn_norm": _dense(index[p + "attn_norm.weight"], d),
                "ffn_norm": _dense(index[p + "ffn_norm.weight"], d),
                "post_attention_norm": _dense(index[p + "post_attention_norm.weight"], d),
                "post_ffw_norm": _dense(index[p + "post_ffw_norm.weight"], d),
                "ffn_gate": PackedLinear(index[p + "ffn_gate.weight"], d),
                "ffn_up": PackedLinear(index[p + "ffn_up.weight"], d),
                "ffn_down": PackedLinear(index[p + "ffn_down.weight"], d),
            }
            if self.head_count_kv[il] == 0:
                layer["type"] = "conv"
                layer["conv_in"] = PackedLinear(index[p + "shortconv.in_proj.weight"], d)
                layer["conv_out"] = PackedLinear(index[p + "shortconv.out_proj.weight"], d)
                layer["conv_kernel"] = _dense(index[p + "shortconv.conv.weight"], d)  # [n_embd, l_cache]
            else:
                layer["type"] = "attn"
                layer["is_swa"] = self.swa_pattern[il]
                layer["nkv"] = self.head_count_kv[il]
                layer["attn_q"] = PackedLinear(index[p + "attn_q.weight"], d)
                layer["attn_k"] = PackedLinear(index[p + "attn_k.weight"], d)
                layer["attn_v"] = PackedLinear(index[p + "attn_v.weight"], d)
                layer["attn_output"] = PackedLinear(index[p + "attn_output.weight"], d)
                layer["attn_gate"] = PackedLinear(index[p + "attn_gate.weight"], d)
                layer["attn_q_norm"] = _dense(index[p + "attn_q_norm.weight"], d)
                layer["attn_k_norm"] = _dense(index[p + "attn_k_norm.weight"], d)
            self.layers.append(layer)
        self._rope_cache = {}

    def rope_cos_sin(self, n_tokens: int, base: float, partial_factors: torch.Tensor | None):
        key = (n_tokens, base, partial_factors is not None, self.device)
        cache = self._rope_cache.get(key)
        if cache is not None:
            return cache
        pos = torch.arange(n_tokens, dtype=torch.float32, device=self.device)
        pairs = self.head_dim // 2
        j = torch.arange(pairs, dtype=torch.float32, device=self.device)
        theta = pos[:, None] * torch.pow(base, -j / pairs)[None, :]
        if partial_factors is not None:
            ff = partial_factors.float()
            theta = theta / ff[None, :]
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        x0 = x[..., :half]
        x1 = x[..., half:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
        return torch.cat([y0, y1], dim=-1)

    def _conv(self, h: torch.Tensor, layer: dict) -> torch.Tensor:
        bcx = layer["conv_in"](h)
        n = self.n_embd
        b = bcx[:, :n]
        c = bcx[:, n:2 * n]
        x = bcx[:, 2 * n:]
        seq = (b * x).transpose(0, 1).unsqueeze(0)
        weight = layer["conv_kernel"].unsqueeze(1)
        padded = F.pad(seq, (self.n_conv - 1, 0))
        out = F.conv1d(padded, weight, groups=n).squeeze(0).transpose(0, 1)
        y = c * out
        return layer["conv_out"](y)

    def _attention(self, h: torch.Tensor, layer: dict, positions, dense_mask, swa_mask) -> torch.Tensor:
        t = h.shape[0]
        head_dim = self.head_dim
        nh = self.n_head
        nkv = layer["nkv"]
        q = layer["attn_q"](h).view(t, nh, head_dim)
        k = layer["attn_k"](h).view(t, nkv, head_dim)
        v = layer["attn_v"](h).view(t, nkv, head_dim)
        q = rms_norm(q, layer["attn_q_norm"], self.eps)
        k = rms_norm(k, layer["attn_k_norm"], self.eps)
        if layer["is_swa"]:
            cos, sin = self.rope_cos_sin(t, self.rope_base_swa, None)
            mask = swa_mask
        else:
            cos, sin = self.rope_cos_sin(t, self.rope_base, self.rope_freqs)
            mask = dense_mask
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)

        rep = nh // nkv
        k_full = k.repeat_interleave(rep, dim=1).to(torch.float16)
        v_full = v.repeat_interleave(rep, dim=1).to(torch.float16)
        q = q.to(torch.float16)
        scale = 1.0 / (head_dim ** 0.5)
        out = torch.empty_like(q)
        banded = layer["is_swa"] and t > 512
        chunk = 512 if banded else 1024
        for qs in range(0, t, chunk):
            qe = min(qs + chunk, t)
            if banded:
                ks = max(0, qs - (self.n_swa - 1))
                ke = qe
                kc = k_full[ks:ke]
                vc = v_full[ks:ke]
                m = swa_mask[qs:qe, ks:ke]
            else:
                kc = k_full
                vc = v_full
                m = mask[qs:qe]
            scores = torch.einsum("qhd,khd->hqk", q[qs:qe], kc) * scale
            scores.masked_fill_(~m.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[qs:qe] = torch.einsum("hqk,khd->qhd", probs, vc)
        gate = torch.sigmoid(layer["attn_gate"](h)).view(t, nh, 1)
        out = (out.float() * gate).reshape(t, nh * head_dim)
        return layer["attn_output"](out)

    def _build_masks(self, t: int, scopes: list[int]):
        device = self.device
        pos = torch.arange(t, device=device)
        sc = torch.tensor(scopes, device=device)
        eye_sc = sc[:, None]
        col_sc = sc[None, :]
        dense_ok = ~((eye_sc != 0) & (col_sc != 0) & (eye_sc != col_sc))
        diff = pos[:, None] - pos[None, :]
        swa_ok = (diff >= 0) & (diff < self.n_swa)
        return dense_ok, swa_ok

    @torch.inference_mode()
    def forward_hidden(self, tokens: list[int], scopes: list[int],
                       image_embeds: list[tuple[int, torch.Tensor]] | None = None):
        device = self.device
        t = len(tokens)
        ids = torch.tensor([tok if tok >= 0 else 0 for tok in tokens], device=device, dtype=torch.int32)
        x = ggml.get_rows(self.emb_packed, self.emb_qtype, self.n_embd, ids, torch.float32)
        if image_embeds:
            x = x.clone()
            for start, rows in image_embeds:
                x[start:start + rows.shape[0]] = rows.to(device=device, dtype=x.dtype)
        dense_mask, swa_mask = self._build_masks(t, scopes)

        for layer in self.layers:
            residual = x
            h = rms_norm(x, layer["attn_norm"], self.eps)
            if layer["type"] == "conv":
                out = self._conv(h, layer)
            else:
                out = self._attention(h, layer, None, dense_mask, swa_mask)
            out = rms_norm(out, layer["post_attention_norm"], self.eps)
            x = residual + out

            h2 = rms_norm(x, layer["ffn_norm"], self.eps)
            act = F.silu(layer["ffn_gate"](h2)) * layer["ffn_up"](h2)
            ffn = layer["ffn_down"](act)
            ffn = rms_norm(ffn, layer["post_ffw_norm"], self.eps)
            x = x + ffn
        return rms_norm(x, self.output_norm, self.eps)

    def logits_at(self, hidden: torch.Tensor, positions: list[int]) -> torch.Tensor:
        idx = torch.tensor(positions, device=self.device, dtype=torch.long)
        h = hidden[idx].contiguous()
        return ggml.mul_mat(self.emb_packed, self.emb_qtype, h)
