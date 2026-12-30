"""Qwen3VLVisionModel DeepStack side outputs on a tiny random tower."""

from __future__ import annotations

import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.models.qwen3_vl import Qwen3VLVisionModel, VisionConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _single_rank():
    # the tower is built from the same TP-aware layers as the text tower
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _tower(deepstack, hidden=64, num_heads=4, intermediate=None):
    vc = VisionConfig(
        hidden_size=hidden, depth=3, num_heads=num_heads, intermediate_size=intermediate or 2 * hidden, patch_size=16, temporal_patch_size=2,
        spatial_merge_size=2, num_position_embeddings=16, out_hidden_size=32, in_channels=3,
        deepstack_visual_indexes=deepstack,
    )
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            tower = Qwen3VLVisionModel(vc)
    finally:
        torch.set_default_dtype(torch.float32)
    for p in tower.state_dict().values():
        p.normal_(0, 0.02)
    return tower, vc


def test_deepstack_levels_ride_as_extra_columns():
    tower, vc = _tower((0, 1))
    feature = torch.zeros(16, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cuda")
    out = tower.forward(feature, [[1, 4, 4]])
    assert out.shape == (4, vc.out_hidden_size * 3)
    keys = tower.state_dict()
    # the DeepStack mergers normalize the merged vector, the final merger each patch
    assert keys["deepstack_merger_list.0.norm.weight"].shape == (64 * 4,)
    assert keys["merger.norm.weight"].shape == (64,)
    assert "deepstack_merger_list.1.linear_fc2.weight" in keys and "deepstack_merger_list.2.norm.weight" not in keys


@pytest.mark.parametrize("deepstack", [(), (0, 1)])
def test_forward_matches_the_naive_forward(deepstack):
    tower, vc = _tower(deepstack)
    feature = torch.randn(64, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cuda")
    out = tower.forward(feature, [[1, 8, 8]])
    assert out.shape == (16, vc.out_hidden_size * (1 + len(deepstack)))
    assert torch.equal(out, tower.forward_naive(feature, [[1, 8, 8]]))


def test_host_streamed_weights_compute_the_same_output():
    tower, vc = _tower((1,))
    feature = torch.randn(64, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cuda")
    resident = tower.forward(feature, [[1, 8, 8]])
    keys = tower.state_dict()
    tower.place_weights("host")
    assert tower.state_dict().keys() == keys.keys()
    assert tower.state_dict()["blocks.0.attn.qkv.weight"].device.type == "cpu"
    assert tower._streamer.device_bytes < sum(t.numel() * 2 for k, t in keys.items() if k.startswith("blocks."))
    for _ in range(2):  # a second forward reuses the staging buffers behind the release events
        assert torch.equal(tower.forward(feature, [[1, 8, 8]]), resident)
    tower.place_weights("gpu")
    assert tower.state_dict()["blocks.0.attn.qkv.weight"].device.type == "cuda"
    assert torch.equal(tower.forward(feature, [[1, 8, 8]]), resident)


def test_images_encoded_in_groups_match_one_at_a_time():
    from types import SimpleNamespace

    from freetoken.models.qwen3_vl.vision import QwenVLVisionMixin

    tower, vc = _tower(())
    for key, p in tower.state_dict().items():
        if "norm" in key and key.endswith("weight"):
            p.fill_(1)
    owner = QwenVLVisionMixin()
    owner.visual = tower
    grids = [(4, 4), (8, 8), (4, 4), (4, 8), (8, 8), (4, 4)]
    items = [SimpleNamespace(feature=torch.randn(h * w, 3 * 2 * 16 * 16, dtype=torch.bfloat16), grid_thw=[1, h, w]) for h, w in grids]
    alone = {id(item): owner.encode(item) for item in items}
    tower.group_patches = 100
    groups = owner.image_groups(items)
    assert [[i.feature.shape[0] for i in group] for group in groups] == [[16, 16, 16, 32], [64], [64]]
    for group in groups:
        embs = owner.encode_group(group).split([i.feature.shape[0] // 4 for i in group])
        for item, emb in zip(group, embs, strict=True):
            ref = alone[id(item)].float()
            assert emb.shape == ref.shape
            assert (emb.float() - ref).norm() < 0.03 * ref.norm()  # bf16 roundings of other GEMM shapes


def test_images_are_shared_between_two_cards(monkeypatch):
    """FREETOKEN_VIT_SPLIT: as many patches on each rank, images of one size next to each other; few patches stay on rank 0."""
    from types import SimpleNamespace

    from freetoken.models.qwen3_vl import vision

    monkeypatch.setattr(vision, "_GROUP_PATCHES", 4096)
    item = lambda h, w: SimpleNamespace(grid_thw=[1, h, w])  # noqa: E731
    owner, sizes = vision.QwenVLVisionMixin(), lambda shares: [(rank, [tuple(i.grid_thw[1:]) for i in g]) for rank, g in shares]
    items = [item(16, 16), item(44, 80), item(32, 32), item(16, 16), item(44, 80), item(32, 32)]
    assert {rank for rank, _ in owner.image_shares(items, 2)} == {0}
    monkeypatch.setattr(vision, "SPLIT", True)
    assert sizes(owner.image_shares(items, 2)) == [(rank, group) for rank in (0, 1) for group in ([(16, 16), (32, 32)], [(44, 80)])]
    assert sizes(owner.image_shares(items[:1] * 3, 2)) == [(0, [(16, 16)] * 3)]
    assert sizes(owner.image_shares(items[1:2], 2)) == [(0, [(44, 80)])]
    big, *small = owner.image_shares([item(44, 80)] + [item(16, 16)] * 8, 2)
    assert big[0] == 0 and [(rank, len(group)) for rank, group in small] == [(1, 8)]


@pytest.mark.parametrize("hidden, intermediate", [(1024, 4096), (1152, 4304)])  # decider-4b's tower, Qwen4's
def test_blocks_on_the_matrix_cores(hidden, intermediate):
    """FREETOKEN_VIT_WMMA: the packed blocks against torch's, images of several sizes together; the reference forward and streamed
    weights find the weights as they were loaded."""
    from freetoken.kernel import packed_gemm

    if not packed_gemm.available():
        pytest.skip("needs a gfx11 GPU")
    tower, vc = _tower((), hidden, 16, intermediate)
    for key, p in tower.state_dict().items():
        if "norm" in key and key.endswith("weight"):
            p.fill_(1)
    loaded = {key: p.clone() for key, p in tower.state_dict().items()}
    grids = [[1, 8, 8], [1, 18, 18], [1, 6, 10]]
    feature = torch.randn(sum(h * w for _, h, w in grids), 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cuda")
    plain = tower.forward(feature, grids).float()
    tower.matrix_cores = True
    packed = tower.forward(feature, grids)
    assert tower._packed and not torch.equal(tower.state_dict()["blocks.0.attn.qkv.weight"], loaded["blocks.0.attn.qkv.weight"])
    assert (packed.float() - plain).norm() < 0.03 * plain.norm()
    assert torch.equal(tower.forward(feature, grids), packed)
    tower.forward_naive(feature, grids)
    assert all(torch.equal(p, loaded[key]) for key, p in tower.state_dict().items())
    tower.place_weights("host")  # packed before they are streamed
    for _ in range(2):
        assert torch.equal(tower.forward(feature, grids), packed)
    tower.forward_naive(feature, grids)
    assert all(torch.equal(p.cuda(), loaded[key]) for key, p in tower.state_dict().items())
    assert torch.equal(tower.forward(feature, grids), packed)
