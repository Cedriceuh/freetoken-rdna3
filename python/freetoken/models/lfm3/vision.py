"""LFM3-VL vision tower + projector for d1-2B (mmproj lfm3vl), in fp32 torch.

Mirrors llama.cpp tools/mtmd/models/lfm3vl.cpp and the lfm3vl image preprocessor.  One still
image is expanded to `(W/32) * (H/32)` 2048-d token rows (2x2 spatial merge in the projector).
"""

from __future__ import annotations

import io
import math

import torch
import torch.nn.functional as F

from freetoken.models.gguf.reader import gguf_tensor_index, load_gguf_metadata

PATCH_SIZE = 16
MERGE = 2
FACTOR = PATCH_SIZE * MERGE
MIN_PIXELS_DEFAULT = 65536
# llama.cpp mtmd loader default cap: 46x46 merged tokens (set_default_max_tokens)
MAX_PIXELS_LLAMACPP = 46 * 46 * FACTOR * FACTOR


def smart_resize(width: int, height: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """qwen3vl/lfm3vl smart_resize: returns (target_w, target_h), multiples of 32."""
    h = float(height)
    w = float(width)
    h_bar = round(h / FACTOR) * FACTOR
    w_bar = round(w / FACTOR) * FACTOR
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        h_bar = math.floor(h / beta / FACTOR) * FACTOR
        w_bar = math.floor(w / beta / FACTOR) * FACTOR
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / FACTOR) * FACTOR
        w_bar = math.ceil(w * beta / FACTOR) * FACTOR
    return max(FACTOR, int(w_bar)), max(FACTOR, int(h_bar))


def preprocess_image_u8(data: bytes, min_pixels: int = MIN_PIXELS_DEFAULT,
                        max_pixels: int = MAX_PIXELS_LLAMACPP) -> tuple[torch.Tensor, int, int]:
    """Decode + resize to a uint8 HWC RGB tensor (normalisation happens on the GPU)."""
    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    tw, th = smart_resize(w, h, min_pixels, max_pixels)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.array(img, dtype="uint8")), th, tw


def preprocess_image(data: bytes, min_pixels: int = MIN_PIXELS_DEFAULT,
                     max_pixels: int = MAX_PIXELS_LLAMACPP) -> tuple[torch.Tensor, int, int]:
    """Decode a still image and return (float32 CHW RGB in [-1, 1], target_h, target_w)."""
    u8, th, tw = preprocess_image_u8(data, min_pixels, max_pixels)
    x = (u8.permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5
    return x, th, tw


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def _layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, eps)


class Lfm3VisionTower:
    def __init__(self, mmproj_path: str, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.device = device
        self.dtype = dtype
        self.meta = load_gguf_metadata(mmproj_path)
        meta = self.meta
        self.n_layer = int(meta["clip.vision.block_count"])
        self.n_embd = int(meta["clip.vision.embedding_length"])
        self.n_ff = int(meta["clip.vision.feed_forward_length"])
        self.n_head = int(meta["clip.vision.attention.head_count"])
        self.n_head_kv = int(meta["clip.vision.attention.head_count_kv"])
        self.head_dim = self.n_embd // self.n_head
        self.eps = float(meta["clip.vision.attention.layer_norm_epsilon"])
        self.min_pixels = int(meta.get("clip.vision.image_min_pixels", MIN_PIXELS_DEFAULT))
        self.max_pixels = min(int(meta.get("clip.vision.image_max_pixels", MAX_PIXELS_LLAMACPP)), MAX_PIXELS_LLAMACPP)
        self.mean = [float(v) for v in meta.get("clip.vision.image_mean", [0.5, 0.5, 0.5])]
        self.std = [float(v) for v in meta.get("clip.vision.image_std", [0.5, 0.5, 0.5])]
        self.rope_theta = 1000000.0

        index = gguf_tensor_index(mmproj_path)

        from freetoken.models.gguf.tensors import dequantized_tensor

        def load(name: str, dt: torch.dtype) -> torch.Tensor:
            return dequantized_tensor(index[name]).to(device=device, dtype=dt)

        dense = lambda name: load(name, dtype)  # noqa: E731
        self.patch_embd_0 = dense("v.patch_embd.weight").view(self.n_embd, 3, PATCH_SIZE, PATCH_SIZE)
        self.patch_embd_1 = dense("v.patch_embd.weight.1").view(self.n_embd, 3, PATCH_SIZE, PATCH_SIZE)
        self.embedding_norm = load("v.embedding_norm.weight", torch.float32)
        self.layers = []
        for il in range(self.n_layer):
            p = f"v.blk.{il}."
            layer = {
                "ln1": load(p + "ln1.weight", torch.float32),
                "ln2": load(p + "ln2.weight", torch.float32),
                "ffn_up": dense(p + "ffn_up.weight"),
                "ffn_gate": dense(p + "ffn_gate.weight"),
                "ffn_down": dense(p + "ffn_down.weight"),
            }
            if f"{p}conv2d_in_proj.weight" in index:
                layer["type"] = "conv"
                layer["conv_in"] = dense(p + "conv2d_in_proj.weight")  # [3072, 1024]
                layer["conv_spatial"] = dense(p + "conv2d_spatial.weight").view(self.n_embd, 1, 3, 3)
                layer["conv_out"] = dense(p + "conv2d_out_proj.weight")  # [1024, 1024]
            else:
                layer["type"] = "attn"
                layer["q"] = dense(p + "attn_q.weight")
                layer["k"] = dense(p + "attn_k.weight")
                layer["v"] = dense(p + "attn_v.weight")
                layer["o"] = dense(p + "attn_out.weight")
                layer["q_norm"] = load(p + "attn_q_norm.weight", torch.float32)
                layer["k_norm"] = load(p + "attn_k_norm.weight", torch.float32)
            self.layers.append(layer)
        self.mm_input_norm_w = load("mm.input_norm.weight", torch.float32)
        self.mm_input_norm_b = load("mm.input_norm.bias", torch.float32)
        self.mm0_w = load("mm.0.weight", torch.float32)
        self.mm0_b = load("mm.0.bias", torch.float32)
        self.mm2_w = load("mm.2.weight", torch.float32)
        self.mm2_b = load("mm.2.bias", torch.float32)

    def _rope_cos_sin(self, ys: torch.Tensor, xs: torch.Tensor):
        half = self.head_dim // 2
        quarter = half // 2
        device = ys.device
        j = torch.arange(quarter, dtype=torch.float32, device=device)
        scale = torch.pow(self.rope_theta, -j / quarter)
        theta_y = ys[:, None].float() * scale[None, :]
        theta_x = xs[:, None].float() * scale[None, :]
        theta = torch.cat([theta_y, theta_x], dim=1)  # [n_pos, 32]
        cos = torch.cos(theta)[None, None, :, :].to(self.dtype)
        sin = torch.sin(theta)[None, None, :, :].to(self.dtype)
        return cos, sin

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x [B, heads, n_pos, 64]; split-half pairs (j, j+32), cos/sin [1, 1, n_pos, 32]
        half = self.head_dim // 2
        x0 = x[..., :half]
        x1 = x[..., half:]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        return torch.cat([y0, y1], dim=-1)

    def _encode_group(self, images: list[torch.Tensor]) -> list[torch.Tensor]:
        device = self.device
        dtype = self.dtype
        if images[0].dtype == torch.uint8:  # HWC u8 from preprocess_image_u8
            u = torch.stack([im.to(device=device) for im in images], dim=0).permute(0, 3, 1, 2).float()
            mean = torch.tensor(self.mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(self.std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            x = ((u / 255.0 - mean) / std).to(dtype)
        else:
            x = torch.stack([im.to(device=device, dtype=dtype) for im in images], dim=0)
        b, _c, th, tw = x.shape
        if th % FACTOR or tw % FACTOR:
            raise ValueError(f"image size {tw}x{th} is not a multiple of {FACTOR}")
        pw = tw // PATCH_SIZE
        ph = th // PATCH_SIZE
        patches = F.conv2d(x, self.patch_embd_0, stride=PATCH_SIZE) + F.conv2d(x, self.patch_embd_1, stride=PATCH_SIZE)
        tokens = patches.flatten(2).transpose(1, 2).contiguous()  # [B, n_pos, 1024]
        n_pos = tokens.shape[1]
        h = _rms_norm(tokens, self.embedding_norm, self.eps)

        idx = torch.arange(n_pos, device=device)
        ys = idx // pw
        xs = idx % pw
        scale = 1.0 / math.sqrt(self.head_dim)
        for layer in self.layers:
            cur = _rms_norm(h, layer["ln1"], self.eps)
            if layer["type"] == "conv":
                proj = cur @ layer["conv_in"].T
                first = proj[:, :, :self.n_embd]
                middle = proj[:, :, self.n_embd:2 * self.n_embd]
                third = proj[:, :, 2 * self.n_embd:]
                gated = (first * third).transpose(1, 2).reshape(b, self.n_embd, ph, pw)
                spatial = F.conv2d(gated, layer["conv_spatial"], padding=1, groups=self.n_embd)
                spatial = spatial.flatten(2).transpose(1, 2)
                cur = middle * spatial
                cur = cur @ layer["conv_out"].T
            else:
                q = (cur @ layer["q"].T).view(b, n_pos, self.n_head, self.head_dim).transpose(1, 2)
                k = (cur @ layer["k"].T).view(b, n_pos, self.n_head_kv, self.head_dim).transpose(1, 2)
                v = (cur @ layer["v"].T).view(b, n_pos, self.n_head_kv, self.head_dim).transpose(1, 2)
                q = _rms_norm(q, layer["q_norm"], self.eps)
                k = _rms_norm(k, layer["k_norm"], self.eps)
                cos, sin = self._rope_cos_sin(ys, xs)
                # rope on [B, heads, n_pos, head_dim]
                q = self._apply_rope(q, cos, sin)
                k = self._apply_rope(k, cos, sin)
                rep = self.n_head // self.n_head_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
                out = torch.empty_like(q)
                chunk = 512
                for qs in range(0, n_pos, chunk):
                    qe = min(qs + chunk, n_pos)
                    scores = torch.matmul(q[:, :, qs:qe], k.transpose(-1, -2)) * scale
                    probs = torch.softmax(scores.float(), dim=-1).to(dtype) if dtype == torch.float32 else torch.softmax(scores, dim=-1)
                    out[:, :, qs:qe] = torch.matmul(probs, v)
                cur = out.transpose(1, 2).reshape(b, n_pos, self.n_head * self.head_dim) @ layer["o"].T
            h = h + cur

            ff_in = _rms_norm(h, layer["ln2"], self.eps)
            up = ff_in @ layer["ffn_up"].T
            gate = ff_in @ layer["ffn_gate"].T
            ff = (F.silu(gate) * up) @ layer["ffn_down"].T
            h = h + ff

        h = _layer_norm(h, self.mm_input_norm_w, self.mm_input_norm_b, 1e-6)
        grid = h.view(b, ph // MERGE, MERGE, pw // MERGE, MERGE, self.n_embd)
        merged = grid.permute(0, 1, 3, 2, 4, 5).reshape(b, (ph // MERGE) * (pw // MERGE), MERGE * MERGE * self.n_embd)
        a = merged @ self.mm0_w.T + self.mm0_b
        a = 0.5 * a * (1.0 + torch.erf(a / math.sqrt(2.0)))
        out = a @ self.mm2_w.T + self.mm2_b
        return [out[i] for i in range(b)]

    @torch.inference_mode()
    def encode_batch(self, images: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode images grouped by pixel size (one batched vision forward per size)."""
        groups: dict[tuple[int, int], list[int]] = {}
        for i, image in enumerate(images):
            if image.dtype == torch.uint8:
                key = (int(image.shape[0]), int(image.shape[1]))
            else:
                key = (int(image.shape[1]), int(image.shape[2]))
            groups.setdefault(key, []).append(i)
        results: list[torch.Tensor | None] = [None] * len(images)
        for idxs in groups.values():
            outs = self._encode_group([images[i] for i in idxs])
            for i, out in zip(idxs, outs):
                results[i] = out
        return results  # type: ignore[return-value]

    @torch.inference_mode()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return self._encode_group([image])[0]
