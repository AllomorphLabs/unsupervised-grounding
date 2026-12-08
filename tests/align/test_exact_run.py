"""The exact engine end to end on the tiny pair (CPU): search, final fit, decode, the run record,
and the decipher scorer reading the result."""

from dataclasses import replace

from grounding.align.exact.run import ExactSettings, run_exact
from grounding.analysis.score import score_decipher
from grounding.runs.record import read_record
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

# the exact engine reads each sentence as its decoder does (ExactFit enforces both)
TINY = replace(TINY, recent_change=True, update_wait_moves=True)


def test_run_end_to_end(pair):  # noqa: F811
    s = ExactSettings(top=4, passes=1, chunk=8, cancel_n=12, cancel_ctx=6, cancel_sent=3)
    summary = run_exact(pair, replace(TINY), "exact-smoke", s, device="cpu", log=lambda _s: None)
    assert summary["selected"] == 0 and len(summary["finalists"]) == 1
    rec = read_record(pair / "align" / "exact-smoke")
    assert rec.config["exact"]["top"] == 4 and rec.commit is not None
    report = score_decipher(pair, "exact-smoke")
    assert 0.0 <= report["result"]["modulo_symmetry"] <= 1.0
