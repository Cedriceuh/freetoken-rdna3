"""The served sampler's contract for ERNIE 5.5 Flash (W4): MultiMax first, then greedy or sampled; bos 2, stop {2, 8}.

The head is where this model differs from a plain one: ``Ernie55Head.forward`` applies MultiMax to the fp32 logits
*before* anything reads them, and MultiMax is not monotone over the whole range -- its slope turns negative at
x ~ 21.58 -- so argmaxing the raw logits can pick a different token than the model does. B5 measured exactly that on
the real weights (raw argmax 1218 at 25.125, MultiMax's 2759). ``sampler_input`` is therefore the only supported way
to get logits for a sampler: it runs the head (stream reduce, norm, untied head, MultiMax) and hands back fp32
logits, so no caller can be tempted to sample the pre-MultiMax tensor.

``sample`` is the eager path's reference sampler with the engine's parameters (temperature, top-k, top-p, a greedy
shortcut at zero temperature); the served path uses ``engine/sample.Sampler`` on the same, already-MultiMaxed logits.
"""

from __future__ import annotations

import torch

# The release's special tokens (E0.4: the vocab is the release's, byte for byte). ``2`` opens every chat turn, and
# the model stops on either end-of-turn id; both are also in the file's special-token table.
BOS_ID = 2
STOP_IDS = frozenset({2, 8})


def sampler_input(streams: torch.Tensor, head) -> torch.Tensor:
    """The fp32 logits a sampler may read: the head's output, MultiMax included (never ``lm_head`` raw)."""
    return head(streams)


def should_stop(token: int) -> bool:
    """Whether a generated id ends the turn: the two stop ids of the release's template."""
    return int(token) in STOP_IDS


def greedy(logits: torch.Tensor) -> int:
    """The lowest-id argmax of one row of (already MultiMaxed) logits."""
    return int(torch.argmax(logits))


def sample(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """One token from one row of logits, the parameters the engine's sampler takes.

    ``temperature == 0`` is greedy (the engine's ``greedy_mask`` path). Otherwise: divide by the temperature, keep
    the ``top_k`` largest, keep the shortest prefix of those whose probability reaches ``top_p`` (top-k then top-p,
    as the served kernels do), renormalize, and draw with ``generator`` so a test can reproduce the draw.
    """
    row = logits.float()
    if temperature <= 0.0:
        return greedy(row)
    scores = row / temperature
    if top_k and top_k < scores.numel():
        threshold = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < threshold, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    if top_p < 1.0:
        ordered, order = torch.sort(probabilities, descending=True)
        cutoff = torch.cumsum(ordered, dim=-1) - ordered
        keep = cutoff < top_p
        keep[0] = True
        mask = torch.zeros_like(probabilities, dtype=torch.bool)
        mask[order[keep]] = True
        probabilities = probabilities.masked_fill(~mask, 0.0)
    probabilities = probabilities / probabilities.sum()
    return int(torch.multinomial(probabilities, 1, generator=generator))


__all__ = ["BOS_ID", "STOP_IDS", "greedy", "sample", "sampler_input", "should_stop"]
