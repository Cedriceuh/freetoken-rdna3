"""Mistral 5 Nano's sparse attention kernels keep their registers: no scratch memory on RDNA3."""
import os
import re
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(getattr(torch.version, "hip", None) is None or not torch.cuda.is_available(),
                                reason="needs a ROCm GPU")

CODE = """
import torch
from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
from freetoken.kvcache.format import FP8_DS_MLA

pages, page = 16, 256
k = torch.zeros(pages, page, 1, 256, dtype=torch.uint8, device="cuda")
scale = torch.ones(pages * page, 1, 2, device="cuda")
table = torch.arange(pages, dtype=torch.int32, device="cuda")[None]
for heads in (16, 8):
    for rows, decode in ((1, True), (3, True), (12, True), (48, False), (300, False), (600, False)):
        q = torch.zeros(rows, heads, 256, dtype=torch.bfloat16, device="cuda")
        indices = torch.arange(2048, dtype=torch.int32, device="cuda").repeat(rows, 1)
        requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
        qsa_sparse_paged_attention(q, k, k, indices, table, requests, decode=decode, kv_format=FP8_DS_MLA, k_scale=scale,
                                   v_scale=scale)
"""


def test_fp8_attention_needs_no_scratch_memory(tmp_path):
    env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path), "FREETOKEN_MISTRAL_FUSED": "1"}
    subprocess.run([sys.executable, "-c", CODE], env=env, check=True)
    kernels = list(tmp_path.glob("*/*.amdgcn"))
    assert len(kernels) >= 4
    scratch = {f.name: int(re.search(r"private_segment_fixed_size: (\d+)", f.read_text())[1]) for f in kernels}
    assert not any(scratch.values()), scratch
