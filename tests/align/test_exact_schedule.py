"""A whole fit through the package's schedule is the prototype driver's (tiny pair, CPU): words-only
rounds
untied, then kind tying, the summary from the words and joint rounds with the inverse prior."""

import dataclasses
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
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.schedule import Stage, cold_start, run
from grounding.align.exact.summary import SummaryFitter
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

# the exact engine reads each sentence as its decoder does (ExactFit enforces both)
TINY = dataclasses.replace(TINY, recent_change=True, update_wait_moves=True)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("variant", ["method", "event+cavity_all"])
def test_schedule_matches_the_prototype_driver(pair, tmp_path, variant):  # noqa: F811
    extra = variant == "event+cavity_all"
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    match = ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    cancel, out, batches = tmp_path / "cancel.pt", tmp_path / "out.pt", tmp_path / "b.pt"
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
            "s1.em=2",
            "s2.kind=1",
            "s2.summary=fit",
            "s2.summary_init=words",
            "s2.em=2",
            "s2.tables_from=words",
            "s2.cavity=all" if extra else "s2.cavity=1",
            *(["event_summary=1"] if extra else []),
            f"s2.inverse={cancel}",
            "s2.inv_beta=1",
            "s2.inv_strength=1",
            f"s2.out={out}",
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    fitb = torch.load(batches, weights_only=False)["fitb"]
    f = make_fit(D, m)
    cold_start(f)
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    sf = SummaryFitter(G, fitb, torch.triu_indices(D.U, D.U, 1))
    inv = InversePrior(torch.load(cancel, weights_only=False), G, "cpu")
    stages = (
        Stage(em=2, summary=False),
        Stage(
            em=2,
            summary=True,
            kind=True,
            inverse=True,
            cavity="all" if extra else True,
            event=extra,
        ),
    )
    g = run(D, m, f, dec, sf, fitb, stages, inverse=inv, log=lambda _s: None)
    want = torch.load(out, weights_only=False)["fit"]
    if extra:
        assert dec.VB is not None and torch.equal(dec.VB, want["VB"])
    for k in ("cs", "cc", "lam", "p0"):
        assert torch.equal(getattr(f.t, k), getattr(want["t"], k)), k
    assert torch.equal(f.tying_[0], want["tying_"][0])
    assert torch.equal(g.Wb, want["gauss"].Wb) and torch.equal(g.A, want["gauss"].A)
