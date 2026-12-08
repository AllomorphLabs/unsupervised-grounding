"""The exact engine runs the two controls that change its models (tiny pair, CPU): the lookup-table
world model (counted transitions in place of the frame model) and the co-occurrence control (no
language model either, so no summaries and no prior: words alone)."""

from dataclasses import replace

import pytest

from grounding.align.decipher import COUNTS, NO_LM
from grounding.align.exact.run import ExactSettings, run_exact
from grounding.analysis.score import score_decipher
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401

TINY = replace(TINY, recent_change=True, update_wait_moves=True)


@pytest.mark.parametrize(
    ("name", "lang", "frame"),
    [("lookup", None, COUNTS), ("cooccurrence", NO_LM, COUNTS)],
)
def test_controls_run_end_to_end(pair, name, lang, frame):  # noqa: F811
    cfg = replace(TINY, frame_model=frame, **({"lang_model": lang} if lang else {}))
    s = ExactSettings(top=4, passes=1, chunk=8, cancel_n=12, cancel_ctx=6, cancel_sent=3)
    logs = []
    summary = run_exact(pair, cfg, f"exact-{name}", s, device="cpu", log=logs.append)
    assert summary["selected"] == 0
    assert any("counted transitions" in x for x in logs)
    report = score_decipher(pair, f"exact-{name}")
    assert 0.0 <= report["result"]["modulo_symmetry"] <= 1.0
