"""The package's world-state graph is the prototype engine's, to the bit (tiny pair, CPU)."""

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer
from grounding.align.exact.graph import build_graph
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def test_graph_matches_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    assert G.K > 1 and len(G.src) > G.K  # every state can stay, and some can change
    sums = torch.zeros(G.K).index_add_(0, G.src, G.Tval)
    assert torch.allclose(sums, torch.ones(G.K))  # normalised per state

    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    out = tmp_path / "graph.pt"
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
            "summary=none",
            "recent=1",
            "graph=model",
            "graph_support=types",
            "graph_tau=1e-3",
            f"export_graph={out}",
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    P = torch.load(out, weights_only=False)
    assert torch.equal(P["views"], G.views)
    assert torch.equal(P["src"], G.src) and torch.equal(P["dst"], G.dst)
    assert torch.equal(P["Tval"], G.Tval)
