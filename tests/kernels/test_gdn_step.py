"""FREETOKEN_GDN_STEP (csrc/jit/gdn_step.cuh): a GatedDeltaNet layer's decode step in one launch, its terms kept beside the
state, against the layer's arithmetic in fp64."""
import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="gfx11 only")
SLOTS = 4


class Layer:
    """One layer's weights (HK key heads) and, a slot each, the reference's state and last three convolution inputs."""

    def __init__(self, hk: int, silu: bool) -> None:
        g = torch.Generator("cuda").manual_seed(hk)
        kw = dict(device="cuda", generator=g)
        self.hk, self.hv, self.conv_dim, self.silu = hk, 2 * hk, 4 * hk * 128, silu
        n = 6 * hk * 128 + 4 * hk
        self.inp = (torch.randint(-90, 91, (n, 2048), dtype=torch.int8, **kw), (1 + torch.rand(n, **kw)) * 6e-4)
        self.out = (torch.randint(-90, 91, (2048, self.hv * 128), dtype=torch.int8, **kw), (1 + torch.rand(2048, **kw)) * 6e-4)
        self.taps = (torch.randn(self.conv_dim, 4, **kw) * 0.5).bfloat16()
        self.a_log, self.dt = torch.rand(self.hv, **kw) * 2 - 3, torch.rand(self.hv, **kw) * 2 - 3
        self.norm = (1 + 0.1 * torch.randn(128, **kw)).bfloat16()
        self.gen = g

    def projected(self, x):
        return (x.double() @ (self.inp[0].double() * self.inp[1].double()[:, None]).T).bfloat16()

    def reference(self, x, state, window):
        """The rows of one request in fp64 -> (output rows, state after each, convolution window after each)."""
        hk, hv, c = self.hk, self.hv, self.conv_dim
        outs, states, windows = [], [], []
        for row in self.projected(x).double():
            taken = torch.cat([window, row[:c, None]], 1)
            window = taken[:, 1:]
            mixed = (taken * self.taps.double()).sum(1)
            mixed = mixed * torch.sigmoid(mixed)
            q, k, v = mixed.split([hk * 128, hk * 128, hv * 128])
            z, b, a = row[c:].split([hv * 128, hv, hv])
            q, k = (t.view(hk, 128) / (t.view(hk, 128).square().sum(1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
            q, k = (t.repeat_interleave(2, 0) for t in (q * 128 ** -0.5, k))
            state = state * torch.exp(-self.a_log.double().exp() * torch.nn.functional.softplus(a + self.dt.double()))[:, None, None]
            dv = torch.sigmoid(b)[:, None] * (v.view(hv, 128) - torch.einsum("hvk,hk->hv", state, k))
            state = state + dv[:, :, None] * k[:, None, :]
            o = torch.einsum("hvk,hk->hv", state, q)
            o = o / (o.square().mean(1, keepdim=True) + 1e-6).sqrt() * self.norm.double()
            z = z.view(hv, 128)
            o = o * torch.sigmoid(z) * (z if self.silu else 1)
            outs.append(o.reshape(-1).bfloat16().double() @ (self.out[0].double() * self.out[1].double()[:, None]).T)
            states.append(state)
            windows.append(window)
        return torch.stack(outs), states, windows


def same_window(got, want):
    """Projected values, the reference's rounded to bf16 from fp64 and not from fp32: a unit in the last place apart at most."""
    return bool(((got.double() - want).abs() <= want.abs() / 127 + 1e-6).all())


@pytest.mark.parametrize("hk,cap,silu", [(9, 12, False), (7, 12, False), (9, 6, False), (7, 9, True), (16, 12, False), (16, 9, True)])
def test_steps_with_rollbacks(hk, cap, silu):
    from freetoken.kernel import gdn_step

    layer = Layer(hk, silu)
    kw = dict(device="cuda", generator=layer.gen)
    state = torch.randn(1, SLOTS, layer.hv, 128, 128, **kw) * 0.05
    conv = torch.randn(1, SLOTS, layer.conv_dim, 3, **kw).bfloat16()
    want_s = [state[0, s].double() for s in range(SLOTS)]
    want_w = [conv[0, s].double() for s in range(SLOTS)]
    terms = gdn_step.StepTerms(state, conv, cap=cap)
    rng = torch.Generator().manual_seed(1)
    worst = 0.0
    # (requests, rows): steps of any depth on slots that change, up to the widest
    for step, (reqs, m) in enumerate([(1, 4), (3, 4), (2, 1), (3, 6), (1, 2), (3, 3), (3, 6), (2, 5), (1, 1), (3, 4), (3, 4)]):
        slots = [1 + (i + step) % (SLOTS - 1) for i in range(reqs)]
        x = torch.randn(reqs * m, 2048, **kw).bfloat16()
        keep = torch.randint(1, m + 1, (reqs,), generator=rng)
        idx = torch.tensor(slots, dtype=torch.int32, device="cuda")
        terms.before_step(slots)
        y = gdn_step.run(terms, 0, x, idx, m, layer.inp, layer.out, layer.taps, layer.a_log, layer.dt, layer.norm,
                         silu_gate=silu, eps=1e-6)
        assert int(terms.sync.abs().sum()) == 0
        for i, s in enumerate(slots):
            ref, states, windows = layer.reference(x[i * m: (i + 1) * m], want_s[s], want_w[s])
            worst = max(worst, float((y[i * m: (i + 1) * m].double() - ref).abs().max() / ref.abs().max()))
            want_s[s], want_w[s] = states[keep[i] - 1], windows[keep[i] - 1]
        terms.commit(idx, keep.cuda(), 0, m)
        if step == 5:  # another reader of the pool in between: a slot settled, then stepped on again
            terms.settle([slots[0]])
            s = slots[0]
            assert same_window(conv[0, s], want_w[s])
            assert float((state[0, s].double() - want_s[s]).abs().max() / want_s[s].abs().max()) < 5e-3
    print("largest error", worst)
    assert worst < 0.012, worst  # the output's bf16 rounding is 0.4 %, the projections' the rest
    terms.settle(range(SLOTS))
    assert int(terms.ctl.abs().sum()) == 0 and not terms.live
    for s in range(1, SLOTS):
        assert same_window(conv[0, s], want_w[s])
        assert float((state[0, s].double() - want_s[s]).abs().max() / want_s[s].abs().max()) < 5e-3


def test_a_row_does_not_depend_on_the_others():
    from freetoken.kernel import gdn_step

    layer = Layer(9, False)
    kw = dict(device="cuda", generator=layer.gen)
    state = torch.randn(1, SLOTS + 3, layer.hv, 128, 128, **kw) * 0.05
    conv = torch.randn(1, SLOTS + 3, layer.conv_dim, 3, **kw).bfloat16()
    x = torch.randn(6 * 6, 2048, **kw).bfloat16()

    def step(rows, slots, m):
        terms = gdn_step.StepTerms(state.clone(), conv)
        return gdn_step.run(terms, 0, rows, torch.tensor(slots, dtype=torch.int32, device="cuda"), m, layer.inp, layer.out,
                            layer.taps, layer.a_log, layer.dt, layer.norm, silu_gate=False, eps=1e-6)

    full = step(x, [1, 2, 3, 4, 5, 6], 6)  # 36 rows: two groups of 32
    for r in (0, 3, 5):
        for m in (1, 4, 6):
            assert torch.equal(step(x[r * 6: r * 6 + m], [r + 1], m), full[r * 6: r * 6 + m])


def test_forgotten_terms_do_not_reach_the_next_owner():
    from freetoken.kernel import gdn_step

    layer = Layer(7, False)
    kw = dict(device="cuda", generator=layer.gen)
    state = torch.randn(1, 2, layer.hv, 128, 128, **kw) * 0.05
    conv = torch.randn(1, 2, layer.conv_dim, 3, **kw).bfloat16()
    first, first_conv = state.clone(), conv.clone()
    x = torch.randn(4, 2048, **kw).bfloat16()
    idx = torch.tensor([1], dtype=torch.int32, device="cuda")
    terms = gdn_step.StepTerms(state, conv)

    def step():
        terms.before_step([1])
        y = gdn_step.run(terms, 0, x, idx, 4, layer.inp, layer.out, layer.taps, layer.a_log, layer.dt, layer.norm,
                         silu_gate=False, eps=1e-6)
        terms.commit(idx, None, 0, 1)
        return y

    y = step()
    terms.forget([1])
    state.copy_(first)
    conv.copy_(first_conv)
    assert torch.equal(step(), y)


@pytest.mark.parametrize("requests,slots,fits", [(2, 50, True), (9, 50, False), (2, 300, False)])
def test_the_step_that_creates_the_terms_owns_its_slots(monkeypatch, requests, slots, fits):
    """Without a graph capture a request's own first step creates the terms: its slot must be settled and forgotten like
    any other. More requests than the kernel's, or slots past 8 bits: the layer keeps its other path."""
    from types import SimpleNamespace as NS

    from freetoken.kernel import gdn_step
    from freetoken.layers.linear_attn import gdn
    from freetoken.layers.quantization.int8_weight_only import Int8WeightOnlyLinearMethod

    monkeypatch.setattr(gdn_step, "available", lambda: True)
    monkeypatch.setattr(gdn, "register_commit", lambda *a: None)
    monkeypatch.setattr(gdn_step, "run", lambda terms, li, x, *a, **k: x)
    method = Int8WeightOnlyLinearMethod.__new__(Int8WeightOnlyLinearMethod)
    proj = NS(quant_method=method, bias=None, weight=None, weight_scale=None, defer_all_reduce=True)
    bf = torch.zeros(1, dtype=torch.bfloat16)
    layer = NS(layer_id=0, in_proj=proj, out_proj=proj, _split_in_proj=False, _out_heads_tiled=False, conv_kernel_size=4,
               num_k_heads=9, num_v_heads=18, head_k_dim=128, conv1d=NS(weight=bf), A_log=None, dt_bias=None,
               _conv_weight=lambda: bf, norm=NS(activation="silu", norm_before_gate=True, group_size=None, weight=bf, eps=1e-6))
    layer._step_fits = lambda *a: gdn.GatedDeltaNet._step_fits(layer, *a)
    pool = NS(step_terms=None, verify_scratch=None, max_requests=2, num_slots=slots, local_index=lambda i: 0,
              recurrent_states=torch.zeros(1, 4, 18, 128, 128, device="cuda"),
              conv_states=torch.zeros(1, 4, 9 * 512, 3, dtype=torch.bfloat16, device="cuda"))
    x = torch.zeros(requests, 2048, dtype=torch.bfloat16, device="cuda")
    batch = NS(is_prefill=False, is_decode=True, phase="decode", spec_m=1, reqs=[NS(linear_slot_idx=3, table_idx=0), NS(linear_slot_idx=None, table_idx=1)])
    y = gdn.GatedDeltaNet._step(layer, x, batch, pool, NS(cache_indices=torch.zeros(requests, dtype=torch.int32, device="cuda")))
    assert (y is x) == fits and (pool.step_terms is not None) == fits
    if fits:
        assert pool.step_terms.live == {1, 3}
