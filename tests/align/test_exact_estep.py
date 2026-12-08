"""The word tables' E-step (``estep.py``), tiny pair, CPU:

- the sampled sums and their M-step reproduce ``GridFit.update`` (a refactor, nothing new);
- the exact sums carry one unit of responsibility per word, as each sampled history does;
- the average of many sampled updates converges to the exact sums, and closer with more samples.
"""

import copy
import dataclasses
import os

import pytest
import torch

from grounding.align.exact.decode import Decoder
from grounding.align.exact.estep import apply_counts, exact_counts, sampled_counts
from tests.align.test_decipher_grid import pair  # noqa: F401
from tests.align.test_exact_speed import fitted  # noqa: F401


def _paths(dec, bt, n, seed):
    Tm, Be = bt.real.shape
    smp = {
        "n": n,
        "node": torch.zeros(Be, n, Tm, dtype=torch.long),
        "moved": torch.zeros(Be, n, Tm, dtype=torch.bool),
        "gen": torch.Generator().manual_seed(seed),
    }
    dec.set_summary(None)
    dec.decode(bt, None, samples=smp, preds=False)
    rep_t = torch.tensor(dec.G.rep_frames, dtype=torch.uint8)
    return [(bt, rep_t[smp["node"].reshape(-1, Tm)], smp["moved"].reshape(-1, Tm))]


def _with_paths(D, n):
    """The decipherer with ``n`` sampled histories per episode (all of them used by the update)."""
    D2 = copy.copy(D)
    D2.cfg = dataclasses.replace(
        D.cfg, update_paths=n, particles=n, update_wait_moves=True, recent_change=True
    )
    return D2


def test_sampled_sums_reproduce_the_update(fitted):  # noqa: F811
    D, G, f, P, bt = fitted
    D8 = _with_paths(D, 8)
    fa, fb = copy.deepcopy(f), copy.deepcopy(f)
    fa.D = fb.D = D8
    dec = Decoder(G, fa, chunk=8, kappa=0.2)
    paths = _paths(dec, bt, 8, 3)
    fa.update(paths, 0)
    apply_counts(fb, sampled_counts(fb, paths), 0)
    for k in ("cs", "cc", "p0", "lam"):
        assert torch.allclose(getattr(fa.t, k), getattr(fb.t, k), rtol=1e-5, atol=1e-7), k
    assert torch.allclose(fa.sig, fb.sig, rtol=1e-5)


def test_exact_sums_carry_one_unit_per_word(fitted):  # noqa: F811
    D, G, f, P, bt = fitted
    D1 = _with_paths(D, 1)
    f1 = copy.deepcopy(f)
    f1.D = D1
    dec = Decoder(G, f1, chunk=8, kappa=0.2)
    acc = exact_counts(dec, [bt])
    ok = (bt.tok < D.V) & bt.real[..., None]  # each real sentence's words
    per_pos = ok.sum((0, 1)).float()
    total = acc["c0"].sum(1) + acc["cT"].sum((1, 2))
    assert torch.allclose(total, per_pos, rtol=1e-4), (total, per_pos)


def test_sampled_sums_converge_to_the_exact_ones(fitted):  # noqa: F811
    D, G, f, P, bt = fitted
    errs = []
    for n in (32, 512):
        Dn = _with_paths(D, n)
        fn = copy.deepcopy(f)
        fn.D = Dn
        dec = Decoder(G, fn, chunk=8, kappa=0.2, sampler="v2")
        ex = exact_counts(dec, [bt])["cT"] / n
        mc = sampled_counts(fn, _paths(dec, bt, n, 11))["cT"] / n
        errs.append(float((mc - ex).abs().sum() / ex.abs().sum()))
    assert errs[1] < 0.6 * errs[0], errs  # 16x the samples: about a quarter of the error
    assert errs[1] < 0.1, errs


def test_exact_em_fits_do_not_depend_on_the_seed(fitted):  # noqa: F811
    from grounding.align.decipher import make_fit
    from grounding.align.exact.schedule import Stage, cold_start, run
    from grounding.align.exact.summary import SummaryFitter

    D, G, f, P, bt = fitted
    Dx = _with_paths(D, 8)
    m = D.matchings()[0]
    out = []
    for seed in (0, 1):
        fx = make_fit(Dx, m)
        cold_start(fx)
        dec = Decoder(G, fx, chunk=8, kappa=0.2)
        dec.estep = "exact"
        stages = (Stage(em=2, summary=False), Stage(em=1, summary=True))
        g = run(Dx, m, fx, dec, SummaryFitter(G, [bt], None), [bt], stages,
                log=lambda _s: None, sample_seed=seed)  # fmt: skip
        out.append((fx.t.cs.clone(), fx.t.cc.clone(), g.Wb.clone()))
    for a, b in zip(out[0], out[1], strict=True):
        assert torch.equal(a, b)


def _sampled_event_sums(dec, bt, g, n, seed, M):
    Tm, Be = bt.real.shape
    U = dec.U
    smp = {
        "n": n,
        "node": torch.zeros(Be, n, Tm, dtype=torch.long),
        "moved": torch.zeros(Be, n, Tm, dtype=torch.bool),
        "kind": torch.zeros(Be, n, Tm, dtype=torch.long),
        "idx": torch.zeros(Be, n, Tm, dtype=torch.long),
        "gen": torch.Generator().manual_seed(seed),
    }
    dec.decode(bt, None, samples=smp, preds=False)
    mv = smp["moved"] & (smp["kind"] == 1)
    b_i, _, t_i = torch.nonzero(mv, as_tuple=True)
    e_i = smp["idx"][mv]
    r = bt.z[t_i, b_i] - M[dec.G.dst[e_i]]
    X = torch.zeros(len(e_i), 2 * U + 1).scatter_(1, dec.event_flips()[e_i], 1.0)[:, : 2 * U]
    return X.T @ X / n, X.T @ r / n


def test_sampled_event_sums_converge_to_the_exact_ones(fitted):  # noqa: F811
    D, G, f, P, bt = fitted
    from grounding.align.exact.summary import SummaryFitter

    g = P["gauss"]
    sf = SummaryFitter(G, [bt], g.pairs)
    M = sf.Phi @ g.Wb
    torch.manual_seed(0)
    errs = []
    for n in (32, 512):
        dec = Decoder(G, f, chunk=8, kappa=0.2, sampler="v2")
        dec.VB = 0.2 * torch.randn(2 * D.U, bt.z.shape[-1])
        dec.set_summary(g, sf.Phi)
        U2 = 2 * D.U
        acc = (torch.zeros(U2, U2), torch.zeros(U2, bt.z.shape[-1]), M)
        st = (torch.zeros(G.K), torch.zeros(G.K, bt.z.shape[-1]))
        dec.decode(bt, st, preds=False, event_acc=acc)
        s0, s1 = _sampled_event_sums(dec, bt, g, n, 5, M)
        errs.append(float((s1 - acc[1]).abs().sum() / acc[1].abs().sum()))
        assert torch.allclose(acc[0].diagonal().sum(), s0.diagonal().sum(), rtol=0.2)
        torch.manual_seed(0)
    assert errs[1] < 0.6 * errs[0], errs


def test_exact_em_with_the_event_summary_does_not_depend_on_the_seed(fitted):  # noqa: F811
    from grounding.align.decipher import make_fit
    from grounding.align.exact.schedule import Stage, cold_start, run
    from grounding.align.exact.summary import SummaryFitter

    D, G, f, P, bt = fitted
    Dx = _with_paths(D, 8)
    m = D.matchings()[0]
    out = []
    for seed in (0, 1):
        fx = make_fit(Dx, m)
        cold_start(fx)
        dec = Decoder(G, fx, chunk=8, kappa=0.2)
        dec.estep = "exact"
        stages = (Stage(em=2, summary=False), Stage(em=2, summary=True, event=True))
        g = run(Dx, m, fx, dec, SummaryFitter(G, [bt], None), [bt], stages,
                log=lambda _s: None, sample_seed=seed)  # fmt: skip
        out.append((fx.t.cs.clone(), fx.t.cc.clone(), g.Wb.clone(), fx.VB.clone()))
    for a, b in zip(out[0], out[1], strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="the fused kernels need a GPU (or Triton's interpreter: TRITON_INTERPRET=1)",
)
def test_fused_exact_sums_match_the_pytorch_ones(fitted):  # noqa: F811
    from grounding.align.decipher import make_fit
    from tests.align.test_exact_speed import _move

    D, G, f, P, bt = fitted
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Gc = type(G)(**{k: _move(v, dev) for k, v in G.__dict__.items()})
    bt_c = type(bt)(**{k: _move(v, dev) for k, v in bt.__dict__.items()})
    fc = make_fit(D, D.matchings()[0])
    fc.__dict__.update({k: _move(v, dev) for k, v in f.__dict__.items() if k != "D"})
    fc.D = _with_paths(D, 8)
    fc.D.dev = dev  # (the update allocates its sums on the fit's device)
    out = {}
    for fused in (False, True):
        dec = Decoder(Gc, fc, chunk=8, kappa=0.2, fused=fused)
        acc = exact_counts(dec, [bt_c])
        out[fused] = acc
    for k in ("c0", "cT", "lamc", "sigc"):
        a, b = out[False][k], out[True][k]
        assert float((a - b).abs().max() / a.abs().max()) < 1e-4, k


@pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="the fused kernels need a GPU (or Triton's interpreter: TRITON_INTERPRET=1)",
)
def test_fused_event_sums_match_the_pytorch_ones(fitted):  # noqa: F811
    """The fused path's event sums, from the kernels and from its PyTorch fallback, match the plain
    pass's. (The fallback once read staying after a change with the event factor, which only an
    arrival carries: 4-9% off on this pair.)"""
    from grounding.align.decipher import make_fit
    from grounding.align.exact.summary import SummaryFitter
    from tests.align.test_exact_speed import _move

    D, G, f, P, bt = fitted
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Gc = type(G)(**{k: _move(v, dev) for k, v in G.__dict__.items()})
    bt_c = type(bt)(**{k: _move(v, dev) for k, v in bt.__dict__.items()})
    fc = make_fit(D, D.matchings()[0])
    fc.__dict__.update({k: _move(v, dev) for k, v in f.__dict__.items() if k != "D"})
    g = _move(P["gauss"], dev)
    sf = SummaryFitter(Gc, [bt_c], g.pairs)
    M = sf.Phi @ g.Wb
    torch.manual_seed(0)
    vb = 0.3 * torch.randn(2 * D.U, bt.z.shape[-1], device=dev)
    U2, dz = 2 * D.U, bt.z.shape[-1]
    out = {}
    for name, fused, kern in (
        ("plain", False, True),
        ("kernels", True, True),
        ("fallback", True, False),
    ):
        dec = Decoder(Gc, fc, chunk=8, kappa=0.2, fused=fused)
        dec.fused_sums = kern
        dec.VB = vb
        dec.set_summary(g, sf.Phi)
        acc = (torch.zeros(U2, U2, device=dev), torch.zeros(U2, dz, device=dev), M)
        st = (torch.zeros(Gc.K, device=dev), torch.zeros(Gc.K, dz, device=dev))
        dec.decode(bt_c, st, preds=False, event_acc=acc)
        out[name] = acc
    for name in ("kernels", "fallback"):
        for i in (0, 1):
            a, b = out["plain"][i], out[name][i]
            err = float((a - b).abs().max() / a.abs().max())
            assert err < 1e-4, (name, i, err)
