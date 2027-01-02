"""Each copy engine gets its queue at the start (kernel/ordered_copy.py claim_engines)."""

import types

import torch

from freetoken.kernel import ordered_copy


def test_claim_engines_copies_once_on_each(monkeypatch):
    calls = []
    module = types.SimpleNamespace(
        create=lambda flag, batches: 7,
        copy=lambda handle, anchor, dst, src, sizes, to_host, first, each, after, value, engine, beside: calls.append(
            (handle, dst.tolist(), src.tolist(), sizes.tolist(), to_host, first, each, engine)),
        destroy=lambda handle: None,
    )
    monkeypatch.setattr(ordered_copy, "_module", lambda: module)
    zeros = torch.zeros
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "zeros", lambda *size, device=None: zeros(*size))
    copier = ordered_copy.OrderedCopier(0)
    source = copier._anchor.data_ptr()
    copier.claim_engines(4096)
    assert calls == [(7, [4096], [source], [4], 1, 0, 0, engine) for engine in (1, 2)]
    assert copier.engine == 1
    copier.close()
