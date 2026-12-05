"""The package's interventional inverse completion is the prototype engine's (tiny pair, CPU):
applied to
the same fitted state with the same cancellation matrix, it gives the same word counts."""

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.graph import build_graph
from grounding.align.exact.inverse import InversePrior
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def test_inverse_matches_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    cancel, st1, dump = tmp_path / "cancel.pt", tmp_path / "st1.pt", tmp_path / "dump.pt"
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
        f"cache={tmp_path / 'b.pt'}",
    ]
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/diagnostics/cancel_matrix.py"),
            str(pair),
            "n=12",
            "n_ctx=6",
            "ctx_sent=3",
            "batch=64",
            "device=cpu",
            f"out={cancel}",
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    subprocess.run(
        eng + ["cold", "summary=none", "em=2", f"out={st1}", *common],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    # the prototype applies the inverse prior to a loaded state at startup;
    # em=0, so the dump holds just that
    subprocess.run(
        eng
        + [
            f"{st1}@fit",
            "summary=none",
            "em=0",
            f"inverse={cancel}",
            "inv_beta=1",
            "inv_strength=1",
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
    InversePrior(torch.load(cancel, weights_only=False), G, "cpu").apply(
        f, D.U, beta=1.0, strength_on=True
    )
    want = torch.load(dump, weights_only=False)["fit"]["t"]
    assert torch.equal(f.t.cc, want.cc) and torch.equal(f.t.pc, want.pc)
