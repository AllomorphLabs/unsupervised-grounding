"""The exact engine's speed-ups (decision 57), on the tiny pair:

- exact ones give the same numbers: a pass that only samples (no read-out, no backward pass) draws
  the same histories as the full pass;
- sampler v2 draws from the exact posterior (its occupancy is as close to the forward-backward sums
  as the old sampler's, and closes in as samples grow);
- the fused kernels (GPU only) give the PyTorch pass's log-likelihoods and posterior sums.
"""

import io
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.decode import Decoder
from grounding.align.exact.graph import build_graph
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def fitted(pair, tmp_path_factory):  # noqa: F811
    """A tiny fit after one words-only and one joint round (from the prototype), its graph and a
    batch."""
    tmp = tmp_path_factory.mktemp("speed")
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    dump, batches = tmp / "dump.pt", tmp / "batches.pt"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/diagnostics/joint_exact.py"), str(pair), str(pair),
         str(cfg), match, "cold", "device=cpu", "recent=1", "tables=1", "features=pairs",
         "tables_mix=1", "kappa=0.2", "chunk=8", "graph=model", "graph_support=types",
         "graph_tau=1e-3", f"cache={batches}", f"decode_dump={dump}", "s1.summary=none", "s1.em=1",
         "s2.summary=fit", "s2.summary_init=words", "s2.em=1", "s2.tables_from=words"],
        check=True, capture_output=True, cwd=ROOT,
    )  # fmt: skip
    P = torch.load(dump, weights_only=False)
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    f = make_fit(D, m)
    f.__dict__.update(P["fit"])
    bt = torch.load(batches, weights_only=False)["fitb"][0]
    return D, G, f, P, bt


def _samples(bt, n, seed, dev="cpu"):
    Tm, Be = bt.real.shape
    return {
        "n": n,
        "node": torch.zeros(Be, n, Tm, dtype=torch.long, device=dev),
        "moved": torch.zeros(Be, n, Tm, dtype=torch.bool, device=dev),
        "gen": torch.Generator(device=dev).manual_seed(seed),
    }


def test_sampling_only_pass_draws_the_same_histories(fitted):
    D, G, f, P, bt = fitted
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    dec.set_summary(None)
    a, b = _samples(bt, 8, 11), _samples(bt, 8, 11)
    dec.decode(bt, None, samples=a)
    dec.decode(bt, None, samples=b, preds=False)
    assert torch.equal(a["node"], b["node"]) and torch.equal(a["moved"], b["moved"])


def _tv_to_exact(dec, bt, G, n, seed):
    real = bt.real.T[:, None, :]
    smp = _samples(bt, n, seed)
    dec.decode(bt, None, samples=smp, preds=False)
    occ = torch.bincount(smp["node"][real.expand_as(smp["node"])], minlength=G.K).double()
    st = (torch.zeros(G.K), torch.zeros(G.K, bt.z.shape[-1]))
    dec.decode(bt, st, preds=False)
    ex = st[0].double()
    return 0.5 * float((occ / occ.sum() - ex / ex.sum()).abs().sum())


def test_sampler_v2_draws_from_the_exact_posterior(fitted):
    D, G, f, P, bt = fitted
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    dec.set_summary(None)
    old = _tv_to_exact(dec, bt, G, 64, 1)
    dec.sampler = "v2"
    new = _tv_to_exact(dec, bt, G, 64, 1)
    many = _tv_to_exact(dec, bt, G, 1024, 2)
    assert new < 1.5 * old + 0.01  # as close as the old sampler, up to sampling noise
    assert many < 0.5 * new  # and closing in with more samples (1/sqrt(16) of the error)


def _move(x, dev):
    """Every tensor, however nested, to ``dev`` (a save-and-load round trip)."""
    buf = io.BytesIO()
    torch.save(x, buf)
    buf.seek(0)
    return torch.load(buf, map_location=dev, weights_only=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
def test_fused_kernels_match_the_pytorch_pass(fitted):
    D, G, f, P, bt = fitted
    dev = "cuda"

    def move(x):
        return _move(x, dev)

    Gc = type(G)(**{k: move(v) for k, v in G.__dict__.items()})
    bt_c = type(bt)(**{k: move(v) for k, v in bt.__dict__.items()})
    fc = make_fit(D, D.matchings()[0])
    fc.__dict__.update({k: move(v) for k, v in f.__dict__.items() if k != "D"})
    out = {}
    for fused in (False, True):
        dec = Decoder(Gc, fc, chunk=8, kappa=0.2, fused=fused)
        dec.set_summary(move(P["gauss"]) if P["gauss"] is not None else None)
        ll = torch.zeros(bt.real.shape[1], dtype=torch.float64, device=dev)
        dec.decode(bt_c, ll_eps=ll)
        st = (torch.zeros(Gc.K, device=dev), torch.zeros(Gc.K, bt.z.shape[-1], device=dev))
        dec.decode(bt_c, st, preds=False)
        out[fused] = (ll, st)
    # the same with the event summary on (random event effects): the kernels carry its factor
    torch.manual_seed(0)
    vb = 0.3 * torch.randn(2 * D.U, bt.z.shape[-1], device=dev)
    for fused in (False, True):
        dec = Decoder(Gc, fc, chunk=8, kappa=0.2, fused=fused)
        dec.VB = vb
        dec.set_summary(move(P["gauss"]))
        ll = torch.zeros(bt.real.shape[1], dtype=torch.float64, device=dev)
        dec.decode(bt_c, ll_eps=ll)
        out[("ev", fused)] = ll
    lea, leb = out[("ev", False)], out[("ev", True)]
    assert float(((lea - leb).abs() / lea.abs().clamp(min=1)).max()) < 1e-5
    (la, sa), (lb, sb) = out[False], out[True]
    assert float(((la - lb).abs() / la.abs().clamp(min=1)).max()) < 1e-5
    assert float((sa[0] - sb[0]).abs().max() / sa[0].abs().max()) < 1e-2
