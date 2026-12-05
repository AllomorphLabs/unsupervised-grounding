"""The package's kind tying is the prototype engine's (tiny pair, CPU): from the same untied state
it
chooses the same ties."""

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.decode import Decoder
from grounding.align.exact.graph import build_graph
from grounding.align.exact.tying import content_background, kind_perms, kind_tie, shared_background
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def test_kind_tying_matches_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    st1, st2, batches = tmp_path / "st1.pt", tmp_path / "st2.pt", tmp_path / "batches.pt"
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
            "bg_shared=1",
            "bg_content=0",
            "graph=model",
            "graph_support=types",
            "graph_tau=1e-3",
            f"cache={batches}",
            "s1.kind=0",
            "s1.summary=none",
            "s1.em=1",
            f"s1.out={st1}",
            "s2.kind=1",
            "s2.summary=fit",
            "s2.summary_init=words",
            "s2.em=1",
            f"s2.out={st2}",
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    f = make_fit(D, m)
    f.__dict__.update(torch.load(st1, weights_only=False)["fit"])
    f.__dict__.pop("gauss", None)
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    judge = torch.load(batches, weights_only=False)["fitb"][:1]

    def bg():
        shared_background(f)
        content_background(f, m, D.V)

    kind_tie(D, m, f, dec, judge, log=lambda _s: None, backgrounds=bg)
    want = torch.load(st2, weights_only=False)["fit"]["tying_"]
    assert torch.equal(f.tying_[0], want[0]) and torch.equal(f.tying_[1], want[1])
    assert kind_perms(D.units.units, D.U, "cpu")  # the tiny world has same-kind things to tie
