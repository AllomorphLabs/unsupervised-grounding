"""One EM round of the package is the prototype engine's (tiny pair, CPU): a words-only round from
the
cold start, and a joint round (summary from the words, split learning, cavity) from a saved
state."""

import dataclasses
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.decode import Decoder
from grounding.align.exact.fit import ExactFit
from grounding.align.exact.graph import build_graph
from grounding.align.exact.summary import SummaryFitter
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

# the exact engine reads each sentence as its decoder does (ExactFit enforces both)
TINY = dataclasses.replace(TINY, recent_change=True, update_wait_moves=True)

ROOT = Path(__file__).resolve().parents[2]


def _same_tables(f, want):
    for k in ("cs", "cc", "lam", "p0"):
        assert torch.equal(getattr(f.t, k), getattr(want["t"], k)), k
    assert torch.equal(f.sig, want["sig"])


def test_rounds_match_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    st1, st2, batches = tmp_path / "st1.pt", tmp_path / "st2.pt", tmp_path / "b.pt"
    eng = [
        sys.executable,
        str(ROOT / "scripts/diagnostics/joint_exact.py"),
        str(pair),
        str(pair),
        str(cfg),
        match,
    ]
    common = [
        "device=cpu",
        "recent=1",
        "tables=1",
        "features=pairs",
        "tables_mix=1",
        "kappa=0.2",
        "chunk=8",
        "bg_shared=1",
        "bg_content=0",
        "graph=model",
        "graph_support=types",
        "graph_tau=1e-3",
        f"cache={batches}",
    ]
    subprocess.run(
        eng + ["cold", "summary=none", "em=1", f"out={st1}", *common],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    subprocess.run(
        eng
        + [
            f"{st1}@fit",
            "summary=none",
            "summary_init=words",
            "em=1",
            "tables_from=words",
            "cavity=1",
            f"out={st2}",
            *common,
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    fitb = torch.load(batches, weights_only=False)["fitb"]
    pairs = torch.triu_indices(D.U, D.U, 1)

    # the words-only round from the cold start
    # (actor share 0, renormalised, as the prototype's cold start)
    f = make_fit(D, m)
    lam = f.t.lam.clone()
    lam[:, -1] = 0.0
    f.t.lam = lam / lam.sum(1, keepdim=True)
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    ef = ExactFit(D, m, f, dec, SummaryFitter(G, fitb, pairs), fitb, log=lambda _s: None)
    # the prototype's start-up: the background rules, then the priors (which apply them again)
    ef.backgrounds()
    ef.priors()
    assert ef.round(None, 0) is None
    _same_tables(f, torch.load(st1, weights_only=False)["fit"])

    # the joint round from the saved state
    f2 = make_fit(D, m)
    f2.__dict__.update(torch.load(st1, weights_only=False)["fit"])
    dec2 = Decoder(G, f2, chunk=8, kappa=0.2)
    ef2 = ExactFit(D, m, f2, dec2, SummaryFitter(G, fitb, pairs), fitb, log=lambda _s: None)
    ef2.backgrounds()
    ef2.priors()
    g0 = ef2.sf.from_words(dec2)
    g1 = ef2.round(g0, 0)
    want = torch.load(st2, weights_only=False)["fit"]
    _same_tables(f2, want)
    assert torch.equal(g1.Wb, want["gauss"].Wb) and torch.equal(g1.A, want["gauss"].A)
