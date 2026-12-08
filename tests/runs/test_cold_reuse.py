"""The scoring stage reuses the search's own fits from scratch (log entry 143) and gets the same
measures as when it fits every reading itself (tiny pair, CPU). The tiny search fits few readings
from scratch, so the test makes one of them the reading the scoring stage must fit."""

import json

import numpy as np

from grounding.align.decipher import GridMatching
from grounding.analysis import measures as measures_mod
from tests.runs.test_fingerprint_pipeline import run_pipeline


def test_reused_fits_give_the_same_measures(tmp_path, monkeypatch):
    monkeypatch.setattr(measures_mod, "check_can_analyse", lambda _c: None)
    run_pipeline(tmp_path)
    pair = tmp_path / "pilot-grid" / "pair-000"
    folder = pair / "align" / "exact"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    selected = GridMatching(
        tuple(summary["matching"]["things"]), tuple(summary["matching"]["places"])
    )
    with np.load(folder / "cold.npz") as z:
        fitted = [
            GridMatching(*(tuple(int(x) for x in s.split(",")) for s in key.split(";")))
            for key in z.files
        ]
    others = [m for m in fitted if m != selected]
    assert others, "the tiny search fitted no other reading from scratch"
    # the scoring stage fits the true reading; make it one the search fitted
    real = measures_mod.true_reading
    monkeypatch.setattr(
        measures_mod, "true_reading", lambda D, p: (others[0], *real(D, p)[1:])
    )  # fmt: skip

    def measured(log):
        return measures_mod.measure_pair(pair, "exact", fits=True, device="cpu", k=0, log=log)

    with_reuse, without = [], []
    a = measured(with_reuse.append)
    (folder / "cold.npz").rename(folder / "cold.off")
    b = measured(without.append)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    assert sum("fitting" in s for s in with_reuse) < sum("fitting" in s for s in without)
