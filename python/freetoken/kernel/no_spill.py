"""FREETOKEN_NO_SPILL (ROCm, default 0): the Qwen path's Triton kernels at launch settings that keep their registers.

A lane has 256 vector registers on RDNA3; past them the compiler spills to scratch memory. Kernels that spill failed on a
7900 XTX under load (FREETOKEN_QSA_NO_SPILL). More warps, or one pipeline stage, hold less at once over the same tiles.
"""
from __future__ import annotations

import os

import torch

ENABLED = torch.version.hip is not None and os.environ.get("FREETOKEN_NO_SPILL", "0") == "1"
