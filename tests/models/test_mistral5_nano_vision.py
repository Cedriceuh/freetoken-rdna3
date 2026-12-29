"""Mistral 5 Nano images: preprocessing, prompt layout, the vision tower against a plain fp32 reference, its loader (CPU)."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from freetoken.distributed import info
from freetoken.message import MMItem
from freetoken.mm import MM_PAD_SHIFT_VALUE
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processors.mistral5_nano import Mistral5NanoMMProcessor, resize_area
from freetoken.models.mistral5_nano.args import Mistral5VisionConfig, parse_vision_config
from freetoken.models.mistral5_nano.vision import Mistral5Vision
from freetoken.models.mistral5_nano.weight import iter_vision_weights, iter_weights, map_vision_weight_name
from freetoken.utils import torch_dtype

IMG, BREAK, END = 10, 12, 13
SECTION = {
    "image_token_id": IMG, "image_break_token_id": BREAK, "image_end_token_id": END, "intermediate_size": 6144,
    "num_hidden_layers": 30, "num_attention_heads": 16, "mm_projector_id": "patch_merge", "spatial_merge_size": 2,
    "hidden_size": 2048, "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14,
    "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
    "projector_gelu_tanh_approximate": True,
}
TINY = Mistral5VisionConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                            num_channels=3, patch_size=2, spatial_merge_size=2, rope_theta=10000.0)
TEXT_HIDDEN = 24
# cv2.resize(..., INTER_AREA) of opencv-python-headless 4.10.0 and 5.1.0: (w, h, new w, new h) -> pixels
CV2_AREA = {
    (9, 7, 4, 3): [[88.937, 125.381, 133.381, 96.683], [120.683, 135.794, 154.968, 129.444], [103.667, 121.825, 152.175, 113.444]],
    (8, 6, 4, 3): [[65.75, 146.75, 99.75, 116.75], [126.75, 107.75, 152.75, 133.75], [123.75, 132.75, 141.75, 150.75]],
    (5, 4, 8, 6): [[0.0, 14.8, 37.0, 66.6, 81.4, 111.0, 133.2, 148.0], [45.5, 61.7, 86.0, 118.4, 134.6, 167.0, 114.5, 79.5], [91.0, 108.6, 135.0, 170.2, 187.8, 223.0, 95.8, 11.0], [182.0, 202.4, 233.0, 69.0, 38.2, 79.0, 109.6, 130.0], [99.5, 121.3, 154.0, 95.2, 91.4, 135.0, 167.7, 189.5], [17.0, 40.2, 75.0, 121.4, 144.6, 191.0, 225.8, 249.0]],
    (9, 3, 5, 4): [[16.444, 69.889, 139.778, 209.667, 23.556], [79.185, 139.37, 85.333, 126.111, 119.481], [141.926, 133.0, 78.296, 127.889, 130.074], [204.667, 50.778, 118.667, 215.0, 55.333]],
}


@pytest.fixture(autouse=True)
def _single_rank():
    saved = info._TP_INFO
    info._TP_INFO = info.DistributedInfo(0, 1)
    yield
    info._TP_INFO = saved


def _processor(**mm):
    return Mistral5NanoMMProcessor(SimpleNamespace(vision_encoder=SECTION), ".", MultimodalConfig(**mm))


def _bytes(image, fmt="PNG", **kw):
    buf = io.BytesIO()
    image.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("case", CV2_AREA, ids=str)
def test_resize_matches_opencv(case):
    w, h, new_w, new_h = case
    y, x = np.mgrid[0:h, 0:w]
    pixels = ((x * 37 + y * 91 + x * y * 7) % 256).astype(np.uint8)
    out = resize_area(np.repeat(pixels[..., None], 3, -1), new_w, new_h)
    assert out.dtype == np.float32 and out.shape == (new_h, new_w, 3)
    np.testing.assert_allclose(out[..., 0], np.array(CV2_AREA[case]), atol=2e-3)
    assert (out[..., 0] == out[..., 2]).all()


def test_an_image_already_on_the_grid_keeps_its_pixels():
    pixels = np.random.default_rng(0).integers(0, 256, (28, 56, 3), dtype=np.uint8)
    assert (resize_area(pixels, 56, 28) == pixels).all()


@pytest.mark.parametrize("size,grid", [
    ((1, 1), (1, 1)), ((28, 28), (1, 1)), ((29, 57), (3, 2)), ((1920, 1080), (31, 55)), ((1540, 1541), (55, 55)),
    ((3080, 3080), (55, 55)), ((3000, 10), (1, 55)), ((10, 3000), (55, 1)),
])
def test_token_grid(size, grid):
    assert _processor().token_grid(*size) == grid


def test_token_budget_shrinks_the_image_and_keeps_its_aspect():
    rows, cols = _processor(image_max_tokens=1024).token_grid(1920, 1080)
    assert 900 < rows * cols <= 1024 and abs(cols / rows - 1920 / 1080) < 0.08
    assert _processor(image_max_tokens=1024).token_grid(280, 280) == (10, 10)  # already under it
    assert _processor(image_max_tokens=1).token_grid(5000, 3) == (1, 1)
    with pytest.raises(ValueError, match="at least 1"):
        _processor(image_max_tokens=0)
    with pytest.raises(ValueError, match="unsupported .* image processor options"):
        _processor(processor_kwargs={"do_resize": False})


def test_prompt_layout_and_patches():
    proc = _processor()
    y, x = np.mgrid[0:56, 0:84]
    pixels = np.stack([x * 3, y * 4, (x + y) % 256], -1).astype(np.uint8)
    raw = _bytes(Image.fromarray(pixels))
    out = proc.apply(torch.tensor([3, IMG, 77, 4]), [raw])
    (item,) = out.mm_items
    pad = item.pad_value
    assert pad >= MM_PAD_SHIFT_VALUE and item.grid_thw == [1, 4, 6]
    assert out.input_ids.tolist() == [3, pad, pad, pad, BREAK, pad, pad, pad, END, 77, 4]
    assert item.offsets == [[1, 4], [5, 8]]
    # patch 7 = row 1, column 1; channel by channel, normalized with CLIP's statistics
    assert item.feature.shape == (24, 588) and item.feature.dtype == torch.bfloat16
    mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    want = torch.stack([(torch.from_numpy(pixels[14:28, 14:28, c].copy()).float() / 255 - mean[c]) / std[c] for c in range(3)])
    assert torch.allclose(item.feature[7].float().view(3, 14, 14), want, atol=0.01)
    # the same picture hits the same cache entry, another shape of the same size does not
    again = proc.apply(torch.tensor([IMG]), [raw]).mm_items[0]
    tall = proc.apply(torch.tensor([IMG]), [_bytes(Image.fromarray(pixels.reshape(84, 56, 3)))]).mm_items[0]
    assert again.hash == item.hash != tall.hash
    with pytest.raises(ValueError):
        proc.apply(torch.tensor([IMG, IMG]), [raw])


def test_transparency_goes_on_white_and_exif_is_applied():
    proc = _processor()
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[0] = (200, 10, 10, 255)
    out = np.asarray(proc.open_image(_bytes(Image.fromarray(rgba, "RGBA"))))
    assert (out[0] == (200, 10, 10)).all() and (out[1:] == 255).all()
    keyed = Image.fromarray(np.full((4, 4, 3), 7, dtype=np.uint8))
    assert (np.asarray(proc.open_image(_bytes(keyed, transparency=(7, 7, 7)))) == 255).all()
    assert (np.asarray(proc.open_image(_bytes(keyed))) == 7).all()
    exif = Image.Exif()
    exif[0x0112] = 6  # turn clockwise to display
    assert proc.open_image(_bytes(Image.new("RGB", (40, 20)), "JPEG", exif=exif)).size == (20, 40)


def _reference(sd, px, rows, cols, vc=TINY):
    """The encoder in plain fp32: a convolution, complex rotations, F.unfold."""
    d, heads = vc.hidden_size, vc.num_attention_heads
    hd = d // heads

    def norm(x, name):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * sd[name + ".weight"]

    kernel = sd["patch_embed.weight"].view(d, vc.num_channels, vc.patch_size, vc.patch_size)
    x = norm(F.conv2d(px[None], kernel, stride=vc.patch_size)[0].flatten(1).T, "ln_pre")
    freqs = 1.0 / vc.rope_theta ** (torch.arange(0, hd, 2).float() / hd)
    angles = torch.cat([torch.outer(torch.arange(rows).float(), freqs[::2])[:, None].expand(-1, cols, -1),
                        torch.outer(torch.arange(cols).float(), freqs[1::2])[None].expand(rows, -1, -1)], -1).reshape(rows * cols, -1)
    turn = torch.polar(torch.ones_like(angles), angles)[:, None]
    for i in range(vc.num_hidden_layers):
        b = f"blocks.{i}."
        y = norm(x, b + "attention_norm")
        q, k, v = ((y @ sd[f"{b}attention.{n}.weight"].T).view(-1, heads, hd) for n in ("wq", "wk", "wv"))
        q, k = (torch.view_as_real(torch.view_as_complex(t.reshape(-1, heads, hd // 2, 2)) * turn).flatten(-2) for t in (q, k))
        att = torch.einsum("qhd,khd->hqk", q, k).div(hd**0.5).softmax(-1)
        x = x + torch.einsum("hqk,khd->qhd", att, v).reshape(-1, d) @ sd[b + "attention.wo.weight"].T
        y = norm(x, b + "ffn_norm")
        w1, w2, w3 = (sd[f"{b}feed_forward.{n}.weight"].T for n in ("w1", "w2", "w3"))
        x = x + (F.silu(y @ w1) * (y @ w3)) @ w2
    image = norm(x, "merger_norm").view(rows, cols, d).permute(2, 0, 1)[None]
    x = F.unfold(image, kernel_size=2, stride=2)[0].T @ sd["merger.weight"].T
    return F.gelu(x @ sd["adapter_in.weight"].T, approximate="tanh") @ sd["adapter_out.weight"].T


def _tower(dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(5)
    with torch_dtype(dtype):
        tower = Mistral5Vision(TINY, TEXT_HIDDEN, 1e-5)
    sd = {n: 1 + 0.1 * torch.randn(t.shape, generator=g) if "norm" in n or n == "ln_pre.weight"
          else torch.randn(t.shape, generator=g, dtype=torch.float32) * 0.2 for n, t in tower.state_dict().items()}
    tower.load_state_dict({n: t.to(device, dtype) for n, t in sd.items()})
    return tower, sd


def _patches(px, rows, cols, p=TINY.patch_size):
    return px.view(3, rows, p, cols, p).permute(1, 3, 0, 2, 4).reshape(rows * cols, -1)


@pytest.mark.parametrize("rows,cols", [(2, 2), (4, 6), (6, 2)])
def test_tower_matches_the_reference(rows, cols, monkeypatch):
    monkeypatch.setattr("freetoken.models.mistral5_nano.vision._MLP_ROWS", 5)  # several pieces, the last one short
    tower, sd = _tower()
    px = torch.randn(3, rows * 2, cols * 2, generator=torch.Generator().manual_seed(1))
    out = tower.forward(_patches(px, rows, cols), rows, cols)
    want = _reference(sd, px, rows, cols)
    assert out.shape == (rows * cols // 4, TEXT_HIDDEN)
    assert torch.allclose(out, want, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_tower_on_the_card_with_and_without_streaming():
    tower, sd = _tower(torch.bfloat16, "cuda")
    px = torch.randn(3, 8, 12, generator=torch.Generator().manual_seed(1))
    patches = _patches(px, 4, 6).to(torch.bfloat16)
    resident = tower.forward(patches, 4, 6)
    want = _reference(sd, px, 4, 6)
    assert F.cosine_similarity(resident.float().cpu(), want, dim=-1).min() > 0.995
    tower.place_weights("host")
    assert torch.equal(tower.forward(patches, 4, 6), resident)
    tower.place_weights("gpu")
    assert torch.equal(tower.forward(patches, 4, 6), resident)


def test_vision_section():
    vc = parse_vision_config(SECTION)
    assert (vc.hidden_size, vc.num_hidden_layers, vc.patch_size, vc.spatial_merge_size) == (2048, 30, 14, 2)
    for change in ({"mm_projector_id": "mlp"}, {"adapter_bias": True}, {"add_pre_mm_projector_layer_norm": False},
                   {"projector_gelu_tanh_approximate": False}):
        with pytest.raises(NotImplementedError, match=next(iter(change))):
            parse_vision_config({**SECTION, **change})


def _raw_names():
    layer = [f"attention.{n}" for n in ("wq", "wk", "wv", "wo")] + [f"feed_forward.{n}" for n in ("w1", "w2", "w3")]
    names = [f"vision_encoder.transformer.layers.{i}.{n}.weight" for i in range(TINY.num_hidden_layers)
             for n in (*layer, "attention_norm", "ffn_norm")]
    return names + ["vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight", "pre_mm_projector_norm.weight",
                    "patch_merger.merging_layer.weight", "vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight"]


def test_checkpoint_names_cover_the_tower(tmp_path):
    from safetensors.torch import save_file

    from tests.models.mistral5_nano_fixture import PARAMS

    tower, sd = _tower()
    assert sorted(map_vision_weight_name(n) for n in _raw_names()) == sorted("visual." + n for n in tower.state_dict())
    assert map_vision_weight_name("layers.0.attention.wq.weight") is None
    assert map_vision_weight_name("image_tokens_fake_quantizer.scale") is None
    with pytest.raises(ValueError, match="unmapped"):
        map_vision_weight_name("vision_encoder.something.weight")

    tensors = {n: sd[map_vision_weight_name(n)[len("visual."):]].contiguous() for n in _raw_names()}
    tensors["vision_encoder.patch_conv.weight"] = tensors["vision_encoder.patch_conv.weight"].reshape(32, 3, 2, 2)
    tensors |= {"image_tokens_fake_quantizer.scale": torch.ones(1), "norm.weight": torch.ones(4)}
    save_file(tensors, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: "consolidated-00001-of-00001.safetensors" for n in tensors}}))
    (tmp_path / "params.json").write_text(json.dumps(PARAMS))
    assert set(dict(iter_weights(str(tmp_path), torch.device("cpu")))) == {"model.norm.weight"}
    loaded = dict(iter_weights(str(tmp_path), torch.device("cpu"), include_vision=True))
    assert loaded.pop("model.norm.weight") is not None
    assert loaded.keys() == {"visual." + n for n in sd}
    assert all(torch.equal(t, sd[n[len("visual."):]]) for n, t in loaded.items())
    alone = dict(iter_vision_weights(str(tmp_path), torch.device("cpu")))
    assert alone.keys() == loaded.keys() and all(torch.equal(t, loaded[n]) for n, t in alone.items())


def test_dummy_item_is_one_token():
    (item,) = _processor().dummy_items(torch.bfloat16, torch.device("cpu"))
    assert isinstance(item, MMItem) and item.offsets == [[0, 1]] and item.feature.shape == (4, 588)
