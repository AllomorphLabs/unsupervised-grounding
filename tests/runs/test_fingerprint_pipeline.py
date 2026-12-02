"""The whole pipeline reproduces bit for bit, and its fingerprint guards the frozen method.

A tiny grid-video pair is made, its models trained, searched and scored twice, in two folders;
the two fingerprints (``grounding.runs.fingerprint``) must agree. With ``GROUNDING_GOLDEN=1`` the
fingerprint is also compared with the one recorded in ``tests/golden/pipeline-cpu.json``: a change
to the code that changes any result, anywhere in the pipeline, fails it. The record holds for the
machine and software it was made on (CPU arithmetic can differ between processors); remake it
with ``GROUNDING_GOLDEN=write`` only for a change meant to alter results, and say so.
"""

import json
import os
from pathlib import Path

import pytest

from grounding.align.decipher import DecipherConfig, decipher_pair
from grounding.analysis.score import score_decipher
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.models.train import ModelsConfig, TrainConfig, train
from grounding.models.transformer import ModelConfig
from grounding.runs.fingerprint import fingerprint

CORPUS = CorpusConfig(world="tiny", episodes=300, min_len=8, max_len=14, observation="grid")
QUICK = TrainConfig(
    steps=20, batch_size=16, lr=3e-3, warmup=5, eval_every=20, max_minutes=1, deterministic=True
)
LANG = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, future=6, summary=8), QUICK)
FRAMES = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, joint=True, joint_hidden=64), QUICK)
SEARCH = DecipherConfig(
    train_episodes=16,
    select_episodes=8,
    score_episodes=8,
    batch=8,
    particles=4,
    candidates=2,
    iterations=2,
    summary_from=1,
    freeze_mixture=1,
    update_paths=2,
    shortlist=2,
    word_kinds="classes",
    screen=3,
    screen_episodes=8,
    screen_iterations=1,
    deterministic=True,
)
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "pipeline-cpu.json"


def run_pipeline(root: Path) -> dict:
    pair = root / "pilot-grid" / "pair-000"
    generate_pair(CORPUS, 0, pair / "data")
    train(pair, "lang", LANG, device="cpu", out=pair / "models" / "lang-ps")
    train(pair, "obs", FRAMES, device="cpu", out=pair / "models" / "obs-joint")
    decipher_pair(pair, SEARCH, "cpu", name="t", log=lambda s: None)
    score_decipher(pair, "t")
    return fingerprint(pair)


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
