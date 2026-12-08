"""Every registered condition's world runs through the method's whole pipeline (smoke; slow: set
GROUNDING_SMOKE=1). Each condition's config with a tiny corpus and tiny models, on the CPU: the
corpora, the frames redrawn from their facts, both models, the exact method's search and its score.
It checks that nothing in a condition's world (a missing object, a fifth place, worlds that differ,
a scrambled world, state vectors) breaks the pipeline; the tiny scores mean nothing."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

import grounding.analysis.measures as measures_mod
import grounding.analysis.score as score_mod
from grounding.data.config import CorpusConfig
from grounding.runs.pair import run_pair
from tests.runs.test_fingerprint_pipeline import FRAMES, LANG, SEARCH, SETTINGS

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
# (the cipher is language only, run by grounding.align.cipher, not this pipeline: tests/align)
ALL = sorted(p for p in (CONFIGS / "conditions").glob("*.yaml") if p.stem != "cipher") + [
    CONFIGS / f"{n}.yaml" for n in ("calibration-b-grid", "rehearsal-b-grid", "rehearsal-b-state")
]


@pytest.mark.skipif(not os.environ.get("GROUNDING_SMOKE"), reason="slow: set GROUNDING_SMOKE=1")
@pytest.mark.parametrize("config", ALL, ids=lambda p: p.stem)
def test_condition_runs_end_to_end(config, tmp_path, monkeypatch):
    # main conditions are locked against analysis until registration. A smoke pair is never one of
    # their registered pairs: its seeds come from a namespace of its own ("smoke:<condition>"), so
    # it shares no seed with any registered pair, and its scores are only checked to exist
    monkeypatch.setattr(score_mod, "check_can_analyse", lambda condition: None)
    monkeypatch.setattr(measures_mod, "check_can_analyse", lambda condition: None)
    # fewer episodes, of their real lengths (much shorter episodes can hide that a thing ever
    # leaves the screen, which the frames' structure is found from)
    cfg = replace(
        CorpusConfig.from_yaml(config), episodes=800, seed_namespace=f"smoke:{config.stem}"
    )
    state = cfg.observation == "state"
    method = replace(SEARCH, structure="statistics") if state else SEARCH
    # GROUNDING_SMOKE_DEVICE=cuda: on the GPU with the fused kernels, as the real runs (the CPU's
    # plain path, the default, takes hours with the frozen search's passes)
    device = os.environ.get("GROUNDING_SMOKE_DEVICE", "cpu")
    # (and with the method's deterministic algorithms, as configs/exact-method.yaml: training leaves
    # PyTorch's strict mode on, under which the prior's GPU median has no version)
    settings = (
        replace(SETTINGS, fused=True, torch_deterministic=True) if device == "cuda" else SETTINGS
    )
    out = run_pair(cfg, 999, tmp_path, device=device, method=method, lang=LANG, frames=FRAMES,
                   settings=settings, condition=config.stem, say=lambda s: None)  # fmt: skip
    assert 0.0 <= out["modulo_symmetry"] <= 1.0
