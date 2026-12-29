"""Mistral 5 Nano image processor: mistral-common's preprocessing, which the image reproduces without its packages.

An image keeps its aspect up to 1540 pixels a side, is stretched to whole 28x28-pixel tokens with OpenCV's INTER_AREA and
normalized with CLIP's statistics. In the prompt it is one row of [IMG] per row of tokens, each closed by [IMG_BREAK] and
the last one by [IMG_END]; only the [IMG] positions take embeddings.
"""

from __future__ import annotations

import io
import math
import struct
from typing import Any

import numpy as np
import torch

from freetoken.message import MMItem
from freetoken.mm import mm_pad_value
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processor import MMProcessor, PromptReplacement, content_hash, on_white

_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)


def _area_taps(src: int, dst: int, enlarge: bool) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV's INTER_AREA along one axis (resize.cpp): ``[dst, taps]`` source indices and their weights.

    An output pixel averages the source pixels it covers or, for an image to ``enlarge``, blends two neighbours.
    """
    ratio = dst / src
    scale = 1.0 / ratio
    d = np.arange(dst)
    if enlarge:
        lo = np.floor(d * scale).astype(np.int64)
        frac = ((d + 1) - (lo + 1) * ratio).astype(np.float32)
        frac = np.where(frac <= 0, 0, frac - np.floor(frac))
        frac = np.where(lo >= src - 1, 0, frac)
        index, weight = np.stack((lo, lo + 1), 1), np.stack((1 - frac, frac), 1)
    else:
        start = d * scale
        end = start + scale
        cell = np.minimum(scale, src - start)
        last = np.minimum(np.floor(end).astype(np.int64), src - 1)
        first = np.minimum(np.ceil(start).astype(np.int64), last)
        index = first[:, None] - 1 + np.arange(int((last - first).max()) + 2)
        weight = ((index >= first[:, None]) & (index < last[:, None])).astype(np.float64)
        head, tail = first - start, end - last
        weight[:, 0] = np.where(head > 1e-3, head, 0)
        weight[d, last - first + 1] = np.where(tail > 1e-3, np.minimum(np.minimum(tail, 1), cell), 0)
        weight /= cell[:, None]
    return index.clip(0, src - 1), weight.astype(np.float32)


def resize_area(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """``cv2.resize(rgb.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)`` of an ``[H, W, 3]`` array."""
    # one axis to enlarge is enough for both to blend
    enlarge = width > rgb.shape[1] or height > rgb.shape[0]
    for axis, size in ((1, width), (0, height)):
        index, weight = _area_taps(rgb.shape[axis], size, enlarge)
        shape = (1, size, 1) if axis else (size, 1, 1)
        rgb = sum(rgb.take(index[:, k], axis) * weight[:, k].reshape(shape) for k in range(index.shape[1]))
    return rgb


class Mistral5NanoMMProcessor(MMProcessor):
    def __init__(self, hf_config: Any, model_path: str, mm: MultimodalConfig) -> None:
        super().__init__(model_path, mm)
        if mm.processor_kwargs:
            raise ValueError(f"unsupported Mistral 5 Nano image processor options: {sorted(mm.processor_kwargs)}")
        if mm.image_max_tokens is not None and mm.image_max_tokens < 1:
            raise ValueError("the image token budget must be at least 1")
        vc = hf_config.vision_encoder
        self.patch, self.merge = vc["patch_size"], vc["spatial_merge_size"]
        self.max_side = vc["max_image_size"]
        self.image_id, self.break_id, self.end_id = (vc[f"image_{k}token_id"] for k in ("", "break_", "end_"))
        self.placeholder = [self.image_id]

    def open_image(self, raw: bytes) -> Any:
        from PIL import Image, ImageOps

        return on_white(ImageOps.exif_transpose(Image.open(io.BytesIO(raw))))

    def token_grid(self, width: int, height: int) -> tuple[int, int]:
        """(rows, cols) of 28x28-pixel tokens; --mm-image-max-tokens shrinks the image further, its aspect kept."""
        if width < 1 or height < 1:
            raise ValueError(f"unsupported image dimensions {width}x{height}")
        cell, budget = self.patch * self.merge, self.mm.image_max_tokens
        ratio = max(height / self.max_side, width / self.max_side)
        while True:
            w, h = (max(round(x / ratio), 1) if ratio > 1 else x for x in (width, height))
            rows, cols = (h - 1) // cell + 1, (w - 1) // cell + 1
            if budget is None or rows * cols <= budget:
                return rows, cols
            ratio = max(ratio, 1.0) * max(math.sqrt(rows * cols / budget), 1.01)

    def process(self, images: list[Any]) -> list[MMItem]:
        items: list[MMItem] = []
        p, cell = self.patch, self.patch * self.merge
        for image in images:
            rows, cols = self.token_grid(*image.size)
            pixels = resize_area(np.asarray(image), cols * cell, rows * cell)
            pixels = torch.from_numpy((pixels / np.float32(255) - _MEAN) / _STD)
            rows, cols = rows * self.merge, cols * self.merge
            # [rows * cols, 3 * p * p] patches in raster order, each channel by channel, in the tower's bf16
            feature = pixels.view(rows, p, cols, p, 3).permute(0, 2, 4, 1, 3).reshape(rows * cols, -1).to(torch.bfloat16)
            item_hash = content_hash(feature, struct.pack("<3i", 1, rows, cols))
            items.append(
                MMItem(
                    modality="image",
                    hash=item_hash,
                    pad_value=mm_pad_value(item_hash),
                    offsets=[],
                    feature=feature,
                    model_specific_data={"grid_thw": [1, rows, cols]},
                )
            )
        return items

    def prompt_replacement(self, item: MMItem) -> PromptReplacement:
        _, rows, cols = item.grid_thw
        full = ([self.image_id] * (cols // self.merge) + [self.break_id]) * (rows // self.merge)
        full[-1] = self.end_id
        return PromptReplacement.select_token_id(full, self.image_id)

    def dummy_items(self, dtype: torch.dtype, device: torch.device) -> list[MMItem]:
        m = self.merge
        return [MMItem(
            modality="image",
            hash=0,
            pad_value=0,
            offsets=[[0, 1]],
            feature=torch.zeros(m * m, 3 * self.patch**2, dtype=dtype, device=device),
            model_specific_data={"grid_thw": [1, m, m]},
        )]


__all__ = ["Mistral5NanoMMProcessor", "resize_area"]
