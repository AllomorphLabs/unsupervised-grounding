"""The package's refit (a fit moved to a swapped matching, the swap's slots reset, refitted, scored
on the
held-out episodes) is the prototype engine's (tiny pair, CPU)."""

import copy
import dataclasses
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.decode import Decoder
from grounding.align.exact.graph import build_graph
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.relabel import relabel
from grounding.align.exact.schedule import Stage, cold_start, run
from grounding.align.exact.search import REFIT, held_out, swap
from grounding.align.exact.summary import SummaryFitter
from grounding.data.load import load_obs
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

# the exact engine reads each sentence as its decoder does (ExactFit enforces both)
TINY = dataclasses.replace(TINY, recent_change=True, update_wait_moves=True)

ROOT = Path(__file__).resolve().parents[2]


def test_refit_matches_the_prototype(pair, tmp_path):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m0 = D.matchings()[0]
    m1 = swap(m0, 0, 1)
    ms = lambda m: ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))  # noqa: E731
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        yaml.safe_dump({k: v for k, v in asdict(TINY).items() if v is not None}), encoding="utf-8"
    )
    cancel, st, dump, batches = (
        tmp_path / "cancel.pt",
        tmp_path / "st.pt",
        tmp_path / "dump.pt",
        tmp_path / "b.pt",
    )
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
        f"cache={batches}",
    ]
    inv = [f"s2.inverse={cancel}", "s2.inv_beta=1", "s2.inv_strength=1"]
    subprocess.run(
        eng
        + [
            ms(m0),
            "cold",
            "s1.kind=0",
            "s1.summary=none",
            "s1.em=2",
            "s2.kind=1",
            "s2.summary=fit",
            "s2.summary_init=words",
            "s2.em=1",
            "s2.tables_from=words",
            "s2.cavity=1",
            *inv,
            f"s2.out={st}",
            *common,
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    r = subprocess.run(
        eng
        + [
            ms(m1),
            f"{st}@fit",
            f"relabel_from={ms(m0)}",
            "event_summary=1",  # the refit's joint stage reads the event summary (REFIT)
            "reset=1",
            "reset_things=0,1",
            "kind=1",
            "s1.summary=none",
            "s1.em=1",
            "s2.summary=fit",
            "s2.summary_init=words",
            "s2.em=1",
            "s2.tables_from=words",
            "s2.cavity=1",
            *inv,
            "select=1",
            f"decode_dump={dump}",
            *common,
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    want_ll = float(re.search(r"joint log-likelihood per sentence (-?[0-9.]+)", r.stdout).group(1))

    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    B = torch.load(batches, weights_only=False)
    fitb, selb = B["fitb"], B["select"]
    pairs = torch.triu_indices(D.U, D.U, 1)
    ip = InversePrior(torch.load(cancel, weights_only=False), G, "cpu")
    f0 = make_fit(D, m0)
    cold_start(f0)
    run(
        D,
        m0,
        f0,
        Decoder(G, f0, chunk=8, kappa=0.2),
        SummaryFitter(G, fitb, pairs),
        fitb,
        (Stage(em=2, summary=False), Stage(em=1, summary=True, kind=True, inverse=True)),
        inverse=ip,
        log=lambda _s: None,
    )
    f = make_fit(D, m1)
    f.__dict__.update(
        {k: copy.deepcopy(v) for k, v in f0.__dict__.items() if k not in ("D", "focus_mask")}
    )
    relabel(D, f, m0, m1, G.views, reset=True, reset_things=(0, 1), log=lambda _s: None)
    dec = Decoder(G, f, chunk=8, kappa=0.2)
    g = run(
        D, m1, f, dec, SummaryFitter(G, fitb, pairs), fitb, REFIT, inverse=ip, log=lambda _s: None
    )
    want = torch.load(dump, weights_only=False)
    for k in ("cs", "cc", "lam", "p0"):
        assert torch.equal(getattr(f.t, k), getattr(want["fit"]["t"], k)), k
    assert torch.equal(g.Wb, want["gauss"].Wb)
    assert round(held_out(dec, g, selb), 4) == want_ll
