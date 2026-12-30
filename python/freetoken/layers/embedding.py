from __future__ import annotations

import os
from typing import Dict, Iterator

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import ShardSpec, get_parallel
from freetoken.utils import div_ceil, init_logger, nvtx_annotate, release_cached_vram

from .base import BaseOP
from .linear import _register_split
from .quantization import LayerKind, QuantConfig, quant_method_for

logger = init_logger(__name__)


class VocabParallelEmbedding(BaseOP):
    """The vocab table, sharded over TP: its ``quant_method`` owns the table, looks rows up, and serves a tied LM head's product."""

    quant_layer_kind = LayerKind.EMBEDDING

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        embed_scale: float | None = None,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        group = get_parallel().tp
        self._group = self._comm = group
        tp_rank = group.rank
        self.tp_size = group.size
        self.num_embeddings = num_embeddings
        self.num_embeddings_tp = div_ceil(num_embeddings, self.tp_size)
        start_idx = self.num_embeddings_tp * tp_rank
        finish_idx = min(start_idx + self.num_embeddings_tp, num_embeddings)
        self.vocab_range = (start_idx, finish_idx - start_idx)
        self.embedding_dim = embedding_dim
        self.prefix = prefix
        # the LM head subclass is a linear and builds its own method
        self.quant_method = None
        if self.quant_layer_kind is LayerKind.EMBEDDING:
            self.quant_method = quant_method_for(quant_config, self, prefix)
            self.quant_method.create_weights(self)
            self.register_shard("weight", ShardSpec(0))
        # Gemma scales embeddings by sqrt(hidden_size). The scale is materialized in
        # the weight dtype (bf16) to match HF, which downcasts the scalar. The GPU
        # scalar is built lazily (model __init__ runs on the meta device) and cached
        # so it is not reallocated inside a captured CUDA graph.
        self._embed_scale = embed_scale
        self._embed_scale_t: torch.Tensor | None = None

    @nvtx_annotate("Embedding")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.quant_method.embed(self, x)
        y = self._group.all_reduce(y)
        if self._embed_scale is not None:
            if self._embed_scale_t is None:
                self._embed_scale_t = torch.tensor(
                    self._embed_scale, dtype=y.dtype, device=y.device
                )
            y = y * self._embed_scale_t
        return y


# FREETOKEN_EMBED_HOST (default 1 on ROCm, 0 elsewhere): an input embedding not tied to the LM head, looked up by the
# indexing kernel, keeps its table in pinned, device-mapped host memory (kernel/host_mapped.py) instead of VRAM. The same
# kernel reads the same rows, one per token across PCIe (5 KiB with 2560 bf16 columns); the VRAM goes to the pools sized
# after the weights (Qwen3.8-Flash-Next: 248,320 x 2560 bf16 rows, 606 MiB a rank at TP=2)
_EMBED_HOST = os.environ.get("FREETOKEN_EMBED_HOST", "1" if torch.version.hip is not None else "0") == "1"


def place_embeddings_on_host(root: BaseOP) -> int:
    """FREETOKEN_EMBED_HOST: move the eligible input tables under ``root`` to mapped host memory; returns the bytes."""
    from freetoken.kernel.host_mapped import host_mapped_empty
    from .quantization.embedding.unquantized import UnquantizedEmbeddingMethod

    if not _EMBED_HOST or not torch.cuda.is_available():
        return 0
    tables: list[VocabParallelEmbedding] = []
    tied: set[int] = set()
    seen: set[int] = set()

    def walk(op: BaseOP) -> None:
        if id(op) in seen:
            return
        seen.add(id(op))
        if isinstance(op, ParallelLMHead):
            if op.tied_embedding is not None:
                tied.add(id(op.tied_embedding))
        elif isinstance(op, VocabParallelEmbedding) and isinstance(op.quant_method, UnquantizedEmbeddingMethod):
            tables.append(op)
        for value in vars(op).values():
            for item in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(item, BaseOP):
                    walk(item)

    walk(root)
    moved = 0
    for op in tables:
        w = op.weight
        if id(op) in tied or not isinstance(w, torch.Tensor) or not w.is_cuda:
            continue
        host = host_mapped_empty(tuple(w.shape), w.dtype, w.device)
        host.copy_(w)
        op.weight = host
        moved += w.numel() * w.element_size()
    w = None  # the last table's VRAM goes back with the others before empty_cache
    if moved:
        torch.cuda.synchronize()
        release_cached_vram()
    return moved


_DUMP_DIR = os.environ.get("FREETOKEN_DUMP_PROMPT_TOPK", "")
_DUMP_COUNT = 0


class ParallelLMHead(VocabParallelEmbedding):
    """The head is a linear layer over the vocab shard: its weights come from ``quant_method``
    unless they are tied to the input embedding."""

    quant_layer_kind = LayerKind.LINEAR

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        tie_word_embeddings: bool = False,
        tied_embedding: VocabParallelEmbedding | None = None,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        uneven: bool = False,
    ):
        super().__init__(num_embeddings, embedding_dim)
        # ``uneven`` (a loader that cuts the head by distributed.split.vocab_shards): the ranks' rows follow
        # FREETOKEN_TP_SPLIT under FREETOKEN_LMHEAD_SPLIT, each rank holding and computing only its own
        self.vocab_shards = None
        if uneven and tied_embedding is None:
            from freetoken.distributed.split import vocab_shards

            self.vocab_shards = vocab_shards(num_embeddings, self.tp_size)
        if self.vocab_shards is not None:
            from freetoken.kernel.triton.int8_gemv import share_config

            self.vocab_range = self.vocab_shards[self._group.rank]
            for _, rows in self.vocab_shards:  # the even head's int8 tiles: the same K order, the same logits
                share_config((rows, embedding_dim), (self.num_embeddings_tp, embedding_dim))
            self.num_embeddings_tp = self.vocab_range[1]
        self.has_bias = bias
        self.prefix = prefix
        self.tied_embedding = tied_embedding
        assert (tied_embedding is not None) == tie_word_embeddings
        if tied_embedding is not None and tied_embedding.quant_method.online:
            # the head multiplies by the whole table every step, which an online table would decode in full each time
            logger.info("--online-quant leaves %s as stored: the LM head is tied to it", tied_embedding.prefix)
            tied_embedding.quant_method = quant_method_for(None, tied_embedding, tied_embedding.prefix)
            tied_embedding.quant_method.create_weights(tied_embedding)
        self.in_features = embedding_dim
        self.out_features = self.num_embeddings_tp
        self.output_sizes = (self.num_embeddings_tp,)
        if tied_embedding is None:
            self.quant_method = quant_method_for(quant_config, self, prefix)
            self.quant_method.create_weights(self)
        self.bias = torch.empty(self.num_embeddings_tp) if bias else None
        # FREETOKEN_SPARSE_LOGITS (set by the engine): decode forwards return this rank's shard of the logits
        self.decode_local = False
        if tied_embedding is None and self.vocab_shards is None:
            _register_split(self, 0, num_embeddings, self._group)
        # set by keep_rows: a head over a subset of the rows, and the token id of each of its rows
        self.kept_rows: tuple[ParallelLMHead, torch.Tensor] | None = None

    def finalize(self) -> None:
        if self.quant_method is not None:
            self.quant_method.finalize(self)

    def keep_rows(self, ids: torch.Tensor, quant_config: QuantConfig | None) -> None:
        """Set ``kept_rows`` to a head with its own weights over only the rows ``ids``, repeated up to a multiple of 128 rows.

        Call after the weights load and before ``finalize_quant``: a kernel's finalize can rewrite the weights so that rows cannot be picked, and ``finalize_quant`` also finalizes the new head.
        """
        # scaled_mm needs N % 16, b12x N % 8, and the sm_120 GEMV's fast path N % 128; a repeated row maps to the same token
        ids = ids[torch.arange(div_ceil(ids.numel(), 128) * 128) % ids.numel()]
        rows = ids.numel()
        with torch.device("meta"):
            head = ParallelLMHead(
                rows,
                self.embedding_dim,
                self.has_bias,
                quant_config=quant_config,
                prefix=self.prefix,
            )
        full = self.state_dict()
        ids = ids.to(next(iter(full.values())).device)
        for name, want in head.state_dict().items():
            have = full[name]
            if want.dim() == 0:
                kept = have.clone()
            elif want.shape[0] >= rows and have.shape[1:] == want.shape[1:] and have.shape[0] - self.num_embeddings == want.shape[0] - rows:
                kept = have.index_select(0, ids)
                if want.shape[0] > rows:
                    # ggml's kernels read past the last row and need zeros there
                    kept = torch.cat([kept, kept.new_zeros(want.shape[0] - rows, *kept.shape[1:])])
            else:
                raise NotImplementedError(f"{self.prefix}.{name} is not stored by row (shape {list(have.shape)}), so the head cannot keep a subset of its rows")
            setattr(head, name, kept)
        self.kept_rows = head, ids

    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not self.tied_embedding:
            return super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        else:
            # pop the lm_head.weights and lm_head.bias if they exist
            possible_weight = f"{prefix}.weight"
            possible_bias = f"{prefix}.bias"
            if possible_weight in state_dict:
                state_dict.pop(possible_weight)
            if possible_bias in state_dict:
                state_dict.pop(possible_bias)

    def _iter_tensors(self, prefix: str = "") -> Iterator[tuple[str, BaseOP, str, torch.Tensor]]:
        # a tied head lists no tensors: its weight is the embedding's, keyed there
        if not self.tied_embedding:
            yield from super()._iter_tensors(prefix)

    def _dump_prompt_topk(self, x: torch.Tensor, k: int = 40, rows: int = 64) -> None:
        """FREETOKEN_DUMP_PROMPT_TOPK=<dir> (tests only): the top-k log-probabilities at every prompt position of a
        prefill chunk, saved by rank 0 as ``<dir>/prompt-<n>.pt`` -- teacher-forced comparison with a reference."""
        global _DUMP_COUNT
        ids, lps = [], []
        for a in range(0, x.shape[0], rows):
            part = x[a: a + rows].contiguous()
            local = self.tied_embedding.quant_method.logits(self.tied_embedding, part, self.bias) \
                if self.tied_embedding is not None else self.logits(part, local=True)
            if self.tp_size > 1:
                local = self.gather_full(local)
            lp = torch.log_softmax(local[:, : self.num_embeddings].float(), dim=-1)
            top = lp.topk(k, dim=-1)
            ids.append(top.indices.cpu())
            lps.append(top.values.cpu())
        if self._group.is_primary():
            import os

            os.makedirs(_DUMP_DIR, exist_ok=True)
            torch.save({"ids": torch.cat(ids), "lp": torch.cat(lps), "input_ids": get_global_ctx().batch.input_ids.cpu()},
                       os.path.join(_DUMP_DIR, f"prompt-{_DUMP_COUNT}.pt"))
        _DUMP_COUNT += 1

    @nvtx_annotate("LMHead")
    def forward(self, x: torch.Tensor, *, export_hidden: bool = True) -> torch.Tensor:
        """``export_hidden=False``: the model hands its own final hidden to ``batch.features``."""
        ctx = get_global_ctx()
        batch = ctx.batch
        bs = batch.size
        if _DUMP_DIR and batch.is_prefill:
            self._dump_prompt_topk(x)
        if batch.is_prefill:
            # decision readout: the caller asked for logits at selected prompt rows (no effect when unset)
            slots = getattr(batch, "decision_slots", None)
            if (kept := getattr(batch, "kept_rows", None)) is not None:  # x: those rows, then each request's last
                batch.decision_logits = self._decision_logits(x[:kept], batch)
                x = x[kept:]
            elif slots is not None and len(slots):
                idx = torch.as_tensor(slots, dtype=torch.long, device=x.device)
                batch.decision_logits = self._decision_logits(x[idx].contiguous(), batch)
        if export_hidden and (features := getattr(batch, "features", None)) is not None:
            features.final_hidden(x)
        if batch.is_prefill and x.shape[0] > bs:  # bs rows: one per request already (the MTP head picks its own)
            indices = batch.attn_metadata.get_last_indices(bs)
            x = x[indices].contiguous()
            del indices
        # FREETOKEN_SPARSE_LOGITS: a decode step keeps this rank's shard (the engine gathers what it needs: gather_full
        # or candidates). A verify step is a decode-row forward too: keep it local so the spec runner gathers once,
        # outside the captured graph (the gathered full logits would be a non-contiguous view).
        decode_rows = batch.is_decode or getattr(batch, "phase", None) == "verify"
        return self.logits(x, local=self.decode_local and decode_rows)

    def _decision_logits(self, x: torch.Tensor, batch) -> torch.Tensor:
        """The logits of ``batch.decision_tokens`` alone, in fp32: bf16 holds a logit of 16 to 32 in steps of 0.125, which a
        temperature of 0.05 turns into jumps of the answer. Without them, every token's as the head gives them."""
        tokens = getattr(batch, "decision_tokens", None)
        weight = getattr(self.tied_embedding if self.tied_embedding is not None else self, "weight", None)
        if tokens is None or self.tp_size > 1 or weight is None or not weight.is_floating_point():
            logits = self.logits(x)
            return logits if tokens is None else logits[:, tokens]
        out = x.float() @ weight[tokens].float().T
        return out if self.bias is None else out + self.bias[tokens].float()

    def logits(self, x: torch.Tensor, local: bool = False) -> torch.Tensor:
        """``num_embeddings`` logits for each row of ``x`` (``local``: this rank's shard at TP > 1); reads no batch state."""
        if self.tied_embedding is not None:
            logits = self.tied_embedding.quant_method.logits(self.tied_embedding, x, self.bias)
        else:
            logits = self.quant_method.apply(self, x)
        if self.tp_size == 1 or local:
            return logits
        return self.gather_full(logits)

    def gather_full(self, logits: torch.Tensor) -> torch.Tensor:
        """This rank's ``[N, vocab / tp]`` logits -> every rank's, ``[N, vocab]``."""
        if self.tp_size == 1:
            return logits
        if self.vocab_shards is not None:  # shards of other widths: gathered at the widest, then side by side
            widest = max(rows for _, rows in self.vocab_shards)
            padded = logits.new_zeros(logits.shape[0], widest)
            padded[:, : logits.shape[1]] = logits
            parts = self._comm.all_gather(padded).view(self.tp_size, logits.shape[0], widest)
            return torch.cat([parts[r, :, :rows] for r, (_, rows) in enumerate(self.vocab_shards)], dim=-1)
        input_shape = logits.shape
        output_tensor = self._comm.all_gather(logits)

        # keyed on rows, not batch size: a verify batch has several rows per request
        if input_shape[0] == 1:
            return output_tensor.view(1, -1)[:, : self.num_embeddings]

        output_tensor = output_tensor.view((self.tp_size,) + input_shape)
        output_tensor = output_tensor.permute(1, 0, 2).contiguous()
        output_tensor = output_tensor.reshape(input_shape[:1] + (self.tp_size * input_shape[1],))
        return output_tensor[:, : self.num_embeddings]

    def candidates(self, logits: torch.Tensor, k: int, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """This rank's ``[N, vocab / tp]`` logits -> ``(vals [N, k] fp32, ids [N, k] int64, argmax [N] int64)`` on every
        rank: what ``torch.topk(k)`` over ``rows`` of the whole rows and ``torch.argmax`` return
        (kernel/triton/vocab_topk.py). Only ``tp * N * 2k`` floats cross between the ranks instead of the ``N * vocab``
        logits."""
        from freetoken.kernel.triton.vocab_topk import merge_candidates, pack_candidates

        start, width = self.vocab_range
        packed = pack_candidates(logits, k, start, width)
        return merge_candidates(self._comm.all_gather(packed) if self.tp_size > 1 else packed, self.tp_size, k, rows)
