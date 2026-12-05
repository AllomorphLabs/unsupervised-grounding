"""The package's decoder is the prototype engine's, to the bit: posterior sums, predictions and
sampled
histories for one batch, words only and with a summary model (tiny pair, CPU)."""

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


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("schedule", ["words", "joint"])
def test_decode_matches_the_prototype(pair, tmp_path, schedule, cache):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    stages = (
        ["summary=none", "em=1"]
        if schedule == "words"
        else [
            "s1.summary=none",
            "s1.em=1",
            "s2.summary=fit",
            "s2.summary_init=words",
            "s2.em=1",
            "s2.tables_from=words",
        ]
    )
    dump, batches = tmp_path / "dump.pt", tmp_path / "batches.pt"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/diagnostics/joint_exact.py"),
            str(pair),
            str(pair),
            str(cfg),
            match,
            "cold",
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
            f"decode_dump={dump}",
            *stages,
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    P = torch.load(dump, weights_only=False)
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    f = make_fit(D, m)
    f.__dict__.update(P["fit"])
    dec = Decoder(G, f, chunk=P["chunk"], kappa=P["kappa"], cache=cache)
    dec.set_summary(P["gauss"])
    bt = torch.load(batches, weights_only=False)["fitb"][0]
    st = (torch.zeros(G.K), torch.zeros(G.K, bt.z.shape[-1]))
    Tm, Be = bt.real.shape
    n = P["update_paths"]
    smp = {
        "n": n,
        "node": torch.zeros(Be, n, Tm, dtype=torch.long),
        "moved": torch.zeros(Be, n, Tm, dtype=torch.bool),
        "gen": torch.Generator().manual_seed(4242),
    }
    preds = dec.decode(bt, st, samples=smp)
    assert preds == P["preds"]
    assert torch.equal(st[0], P["stats"][0]) and torch.equal(st[1], P["stats"][1])
    assert torch.equal(smp["node"], P["node"]) and torch.equal(smp["moved"], P["moved"])
    if schedule == "joint":
        assert P["gauss"] is not None
