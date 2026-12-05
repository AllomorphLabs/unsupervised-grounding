"""The package's first summary model (fitted to the words' posteriors) is the prototype engine's
(tiny pair, CPU)."""

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.decode import Decoder
from grounding.align.exact.graph import build_graph
from grounding.align.exact.summary import SummaryFitter
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def test_summary_from_words_matches_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    st1, dump, batches = tmp_path / "st1.pt", tmp_path / "dump.pt", tmp_path / "b.pt"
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
        "graph=model",
        "graph_support=types",
        "graph_tau=1e-3",
        f"cache={batches}",
        "select=1",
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
            "init_select=1",
            "init_only=1",
            f"decode_dump={dump}",
            *common,
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    f = make_fit(D, m)
    f.__dict__.update(torch.load(st1, weights_only=False)["fit"])
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    fitb = torch.load(batches, weights_only=False)["fitb"]
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    pairs = torch.triu_indices(D.U, D.U, 1)
    g = SummaryFitter(G, fitb, pairs).from_words(dec)
    want = torch.load(dump, weights_only=False)["gauss"]
    assert torch.equal(g.Wb, want.Wb) and torch.equal(g.A, want.A)
