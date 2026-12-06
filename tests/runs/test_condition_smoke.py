"""Every registered condition's world runs through the method's whole pipeline (smoke; slow: set
GROUNDING_SMOKE=1). Each condition's config with a tiny corpus and tiny models, on the CPU: the
corpora, the frames redrawn from their facts, both models, the exact method's search and its score.
It checks that nothing in a condition's world (a missing object, a fifth place, worlds that differ,
a scrambled world, state vectors) breaks the pipeline; the tiny scores mean nothing."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

import grounding.analysis.score as score_mod
from grounding.data.config import CorpusConfig
from grounding.runs.pair import run_pair
from tests.runs.test_fingerprint_pipeline import FRAMES, LANG, SEARCH, SETTINGS

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ALL = sorted((CONFIGS / "conditions").glob("*.yaml")) + [
    CONFIGS / f"{n}.yaml" for n in ("calibration-b-grid", "rehearsal-b-grid", "rehearsal-b-state")
]


@pytest.mark.skipif(not os.environ.get("GROUNDING_SMOKE"), reason="slow: set GROUNDING_SMOKE=1")
@pytest.mark.parametrize("config", ALL, ids=lambda p: p.stem)
def test_condition_runs_end_to_end(config, tmp_path, monkeypatch):
    # main conditions are locked against analysis until registration; a smoke pair isn't one of
    # their registered pairs (a tiny corpus, pair 999), so its score may be read
    monkeypatch.setattr(score_mod, "check_can_analyse", lambda condition: None)
    # fewer episodes, of their real lengths (much shorter episodes can hide that a thing ever
    # leaves the screen, which the frames' structure is found from)
    cfg = replace(CorpusConfig.from_yaml(config), episodes=800)
    state = cfg.observation == "state"
    method = replace(SEARCH, structure="statistics") if state else SEARCH
    out = run_pair(cfg, 999, tmp_path, device="cpu", method=method, lang=LANG, frames=FRAMES,
                   settings=SETTINGS, condition=config.stem, say=lambda s: None)  # fmt: skip
    assert 0.0 <= out["modulo_symmetry"] <= 1.0
