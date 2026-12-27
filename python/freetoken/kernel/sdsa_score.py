"""Indexer scores of Mistral 5 Nano's sparse attention for a few query rows a request (csrc/jit/sdsa_score.cuh)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

GROUPS = (1, 2, 3, 4, 8, 16)


@lru_cache(maxsize=None)
def _module():
    return load_jit("sdsa_score", "v2", cuda_files=["sdsa_score.cuh"],
                    cuda_wrappers=[("run", "&SdsaScore::run"), ("chunk", "&SdsaScore::chunk")])


def sdsa_scores(q: torch.Tensor, weights: torch.Tensor, index_rows: torch.Tensor, block_table: torch.Tensor,
                token_to_req: torch.Tensor, positions: torch.Tensor, seq_lens: torch.Tensor, logits: torch.Tensor,
                visible: torch.Tensor, *, group: int = 1) -> None:
    """``sdsa_indexer_scores_paged`` with fp16 queries [T, 4, 128] (the same E4M3 code values, exact); each ``group``
    consecutive rows belong to one request and share the reads of its keys."""
    _module().run(q, weights, index_rows, block_table, positions, seq_lens, token_to_req, logits, visible, group)


def sdsa_scores_chunk(q: torch.Tensor, weights: torch.Tensor, index_rows: torch.Tensor, page_table_row: torch.Tensor,
                      visible: torch.Tensor, logits: torch.Tensor, *, group: int = 64) -> None:
    """``sdsa_indexer_scores_paged_prefill`` with fp16 queries [T, 4, 128]: a prompt chunk's rows of one request."""
    _module().chunk(q, weights, index_rows, page_table_row, visible, logits, group)
