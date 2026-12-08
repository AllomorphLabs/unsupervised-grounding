"""The whole pipeline reproduces bit for bit, and its fingerprint guards the frozen method.

A tiny grid-video pair is run end to end by the method's own pipeline (``grounding.runs.pair``:
corpora, frames redrawn from their facts, both models trained, the exact method's search and its
score), twice, in two folders; the two fingerprints (``grounding.runs.fingerprint``) must agree.
On the CPU the fused GPU kernels are off (the plain path, which they match to rounding; technical
decision 57). With ``GROUNDING_GOLDEN=1`` the fingerprint is also compared with the one recorded in
``tests/golden/pipeline-cpu.json``: a change to the code that changes any result, anywhere in the
pipeline, fails it. The record holds for the machine and software it was made on (CPU arithmetic
can differ between processors); remake it with ``GROUNDING_GOLDEN=write`` only for a change meant to
alter results, and say so.
"""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from grounding.align.exact.run import ExactSettings
from grounding.data.config import CorpusConfig
from grounding.models.train import ModelsConfig, TrainConfig
from grounding.models.transformer import ModelConfig
from grounding.runs.fingerprint import fingerprint
from grounding.runs.pair import run_pair
from tests.align.test_decipher_grid import TINY

CORPUS = CorpusConfig(world="tiny", episodes=300, min_len=8, max_len=14, observation="grid")
QUICK = TrainConfig(
    steps=20, batch_size=16, lr=3e-3, warmup=5, eval_every=20, max_minutes=1, deterministic=True
)
LANG = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, future=6, summary=8), QUICK)
FRAMES = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, joint=True, joint_hidden=64), QUICK)
SEARCH = replace(
    TINY,
    recent_change=True,
    update_wait_moves=True,
    deterministic=True,
    inverse_support=True,
    sort_episodes=True,
)
SETTINGS = ExactSettings(
    top=4, passes=4, chunk=8, cancel_n=12, cancel_ctx=6, cancel_sent=3, cache=False,
    sampler="v2", fused=False, estep="exact", settled_z=10.0, verify=True, tie_tests=2,
)  # fmt: skip
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "pipeline-cpu.json"


def run_pipeline(root: Path) -> dict:
    run_pair(CORPUS, 0, root, device="cpu", method=SEARCH, lang=LANG, frames=FRAMES,
             settings=SETTINGS, condition="pilot-grid", say=lambda s: None)  # fmt: skip
    return fingerprint(root / "pilot-grid" / "pair-000")


@pytest.fixture(scope="module")
def prints(tmp_path_factory):
    return [run_pipeline(tmp_path_factory.mktemp(f"run{i}")) for i in (1, 2)]


def test_the_pipeline_reproduces_bit_for_bit(prints):
    a, b = prints
    assert a["models"] and a["align"] and a["scores"]
    assert a == b


@pytest.mark.skipif(not os.environ.get("GROUNDING_GOLDEN"), reason="set GROUNDING_GOLDEN=1")
def test_the_pipeline_matches_its_recorded_fingerprint(prints):
    if os.environ["GROUNDING_GOLDEN"] == "write":
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(prints[0], indent=1, sort_keys=True), encoding="utf-8")
    assert prints[0] == json.loads(GOLDEN.read_text(encoding="utf-8"))
