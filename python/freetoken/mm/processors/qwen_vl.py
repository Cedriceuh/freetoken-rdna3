"""Qwen VL family image processor (Qwen2-VL through Qwen3.8): patch-grid ViT with a spatial merger, 3-axis rope positions."""

from __future__ import annotations

import io
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from freetoken.message import MMItem
from freetoken.mm import mm_pad_value
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processor import MMProcessor, PromptReplacement, content_hash, image_positions, on_white


class QwenVLMMProcessor(MMProcessor):
    def __init__(self, hf_config: Any, model_path: str, mm: MultimodalConfig) -> None:
        super().__init__(model_path, mm)
        vc = hf_config.vision_config
        self.image_token_id = hf_config.image_token_id
        self.placeholder = [self.image_token_id]
        self.merge = vc.spatial_merge_size
        self.pixels_per_token = (vc.patch_size * vc.spatial_merge_size) ** 2
        self.patch_dim = vc.in_channels * vc.temporal_patch_size * vc.patch_size**2
        self.channels, self.patch = vc.in_channels, vc.patch_size
        self._levels: torch.Tensor | None = None
        self.is_mrope = "mrope_section" in hf_config.text_config.rope_parameters

    def get_mm_processor_kwargs(self, mm: MultimodalConfig) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"return_tensors": "pt"}
        if mm.image_min_tokens is not None or mm.image_max_tokens is not None:
            # the budget travels as pixel areas in size.shortest_edge / longest_edge; bare min/max_pixels kwargs are ignored
            size = dict(self._image_processor().size)
            if mm.image_min_tokens is not None:
                size["shortest_edge"] = mm.image_min_tokens * self.pixels_per_token
            if mm.image_max_tokens is not None:
                size["longest_edge"] = mm.image_max_tokens * self.pixels_per_token
            kwargs["size"] = size
        return {**kwargs, **mm.processor_kwargs}

    def open_image(self, raw: bytes) -> Any:
        from PIL import Image

        image = Image.open(io.BytesIO(raw))
        # without its alpha, a transparent picture shows whatever its hidden pixels hold: black text on black
        return on_white(image) if image.has_transparency_data else image.convert("RGB")

    def _pixel_levels(self) -> torch.Tensor | None:
        """[channels, 256] bf16: what the processor's rescale and normalize make of a pixel; None when it hides them or has other
        settings than its own, and is then called whole."""
        processor = self._image_processor()
        if self._levels is None:
            if not hasattr(processor, "rescale_and_normalize") or self.mm.processor_kwargs or not processor.do_resize:
                return None
            ramp = torch.arange(256, dtype=torch.uint8).expand(1, self.channels, 1, 256)
            p = processor
            out = p.rescale_and_normalize(ramp, p.do_rescale, p.rescale_factor, p.do_normalize, p.image_mean, p.image_std)
            self._levels = out[0, :, 0].to(torch.bfloat16).contiguous()
        return self._levels

    def process(self, images: list[Any]) -> list[MMItem]:
        self._pixel_levels()
        return self._map(self._item, images)

    def _patch_bytes(self, image: Any) -> tuple[torch.Tensor, list[int]]:
        """(the resized image's bytes by patch, one frame of them; its grid): the processor's resize and layout without its call,
        whose Python takes ten times as long as a small image's pixels."""
        processor, p, m = self._image_processor(), self.patch, self.merge
        size = self.get_mm_processor_kwargs(self.mm).get("size") or processor.size
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        x = processor.resize(images=x, size=SimpleNamespace(**dict(size)), resample=processor.resample, factor=p * m)[0]
        h, w = x.shape[1] // p, x.shape[2] // p
        x = x.reshape(self.channels, h // m, m, p, w // m, m, p).permute(1, 4, 2, 5, 0, 3, 6)
        return x.reshape(h * w, -1), [1, h, w]

    def _item(self, image: Any) -> MMItem:
        levels, extra = self._pixel_levels(), {}
        if levels is not None:
            # a quarter of the bf16 values of the two frames: the tower looks the levels up (vision.pixels)
            pixels, (t, h, w) = self._patch_bytes(image)
            extra["levels"] = levels
        else:
            out = self._image_processor()(images=image, **self.get_mm_processor_kwargs(self.mm))
            pixels = out["pixel_values"].to(torch.bfloat16)
            t, h, w = (int(n) for n in out["image_grid_thw"][0].tolist())
            if t != 1:
                raise ValueError("video/temporal input is not supported")
        # hash the wire buffer: the exact tensor the cache and radix key agree on
        item_hash = content_hash(pixels, struct.pack("<3i", t, h, w))
        return MMItem(
            modality="image",
            hash=item_hash,
            pad_value=mm_pad_value(item_hash),
            offsets=[],
            feature=pixels,
            model_specific_data={"grid_thw": [t, h, w], **extra},
        )

    def prompt_replacement(self, item: MMItem) -> PromptReplacement:
        t, h, w = item.grid_thw
        n_tokens = (t * h * w) // (self.merge * self.merge)
        return PromptReplacement([self.image_token_id] * n_tokens)

    def image_grid(self, item: MMItem) -> tuple[int, int]:
        _, h, w = item.grid_thw
        return h // self.merge, w // self.merge

    def positions(self, length: int, items: list[MMItem]) -> tuple[torch.Tensor, int] | None:
        if not self.is_mrope:
            return None
        blocks = []
        for item in items:
            ((start, end),) = item.offsets
            rows, cols = self.image_grid(item)
            blocks.append((start, end - start, rows, cols))
        return image_positions(length, blocks)

    def dummy_items(self, dtype: torch.dtype, device: torch.device) -> list[MMItem]:
        merge = self.merge
        return [MMItem(
            modality="image",
            hash=0,
            pad_value=0,
            offsets=[[0, 1]],
            feature=torch.zeros(merge * merge, self.patch_dim, dtype=dtype, device=device),
            model_specific_data={"grid_thw": [1, merge, merge]},
        )]


__all__ = ["QwenVLMMProcessor"]
