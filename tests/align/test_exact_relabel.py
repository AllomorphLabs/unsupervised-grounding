"""Moving a fit to another matching with a reset is the prototype engine's (tiny pair, CPU)."""

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer, GridMatching, make_fit
from grounding.align.exact.graph import build_graph
from grounding.align.exact.relabel import relabel
from grounding.align.exact.tying import content_background, shared_background
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def test_relabel_matches_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m0 = D.matchings()[0]
    v = list(m0.things) + list(m0.places)
    v[0], v[1] = v[1], v[0]  # a swap of the first two things
    n = len(m0.things)
    m1 = GridMatching(tuple(v[:n]), tuple(v[n:]))
    ms = lambda m: ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))  # noqa: E731
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    st, dump = tmp_path / "st.pt", tmp_path / "dump.pt"
    eng = [
        sys.executable,
        str(ROOT / "scripts/diagnostics/joint_exact.py"),
        str(pair),
        str(pair),
        str(cfg),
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
        f"cache={tmp_path / 'b.pt'}",
    ]
    subprocess.run(
        eng
        + [
            ms(m0),
            "cold",
            "s1.summary=none",
            "s1.em=1",
            "s2.summary=fit",
            "s2.summary_init=words",
            "s2.em=1",
            "s2.tables_from=words",
            f"s2.out={st}",
            *common,
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    subprocess.run(
        eng
        + [
            ms(m1),
            f"{st}@fit",
            f"relabel_from={ms(m0)}",
            "reset=1",
            "reset_places=0",
            "summary=fit",
            "em=0",
            f"decode_dump={dump}",
            *common,
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    f = make_fit(D, m0)
    f.__dict__.update(torch.load(st, weights_only=False)["fit"])
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    relabel(D, f, m0, m1, G.views, reset=True, reset_places=[0], log=lambda _s: None)
    shared_background(f)  # the prototype's start-up after loading
    content_background(f, m1, D.V)
    shared_background(f)
    content_background(f, m1, D.V)
    want = torch.load(dump, weights_only=False)
    for k in ("cs", "cc", "p0"):
        assert torch.equal(getattr(f.t, k), getattr(want["fit"]["t"], k)), k
    assert torch.equal(f.gauss.Wb, want["gauss"].Wb)
