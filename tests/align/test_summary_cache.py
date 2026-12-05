"""Cached language-model summaries are the same bit for bit as freshly computed ones."""

import torch

from grounding.align.decipher import DecipherConfig, make_batches, sample
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.data.load import load_lang
from grounding.models.train import ModelsConfig, TrainConfig, load_model, train
from grounding.models.transformer import ModelConfig
from grounding.runs.record import read_record

QUICK = TrainConfig(steps=10, batch_size=8, lr=3e-3, warmup=2, eval_every=10, max_minutes=1)
LANG = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, future=4, summary=8), QUICK)


def test_cached_summaries_are_identical(tmp_path):
    pair = tmp_path / "pilot-grid" / "pair-000"
    generate_pair(CorpusConfig(world="tiny", episodes=120, min_len=6, max_len=10), 0, pair / "data")
    train(pair, "lang", LANG, device="cpu", out=pair / "models" / "lang-ps")
    lm = load_model(pair / "models" / "lang-ps", "cpu")
    lang = load_lang(pair / "data")
    cfg = DecipherConfig(train_episodes=12, select_episodes=4, score_episodes=4, batch=4)
    eps = sample(lang, read_record(pair / "data").seed, cfg)["fit"]
    plain = make_batches(lang, eps, cfg, lm, "cpu")
    cache: dict = {}
    first = make_batches(lang, eps, cfg, lm, "cpu", cache)
    assert len(cache) == len(eps)
    second = make_batches(lang, eps, cfg, lm, "cpu", cache)  # every summary from the cache
    for a, b, c in zip(plain, first, second, strict=True):
        assert torch.equal(a.z, b.z) and torch.equal(a.z, c.z)
        assert torch.equal(a.tok, c.tok) and torch.equal(a.real, c.real)
