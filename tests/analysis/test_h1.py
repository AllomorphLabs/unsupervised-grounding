"""H1's measures (technical decision 40), on a tiny corpus and an untrained model."""

import numpy as np
import pytest
import torch

from grounding.analysis.h1 import (
    H1Config,
    Renderer,
    boundaries,
    fact_values,
    linear_probe,
    next_events,
    next_sentence_logprobs,
    sentence_states,
)
from grounding.analysis.labels import load_lang_labels
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.data.load import load_lang
from grounding.models.transformer import LanguageModel, ModelConfig
from grounding.render.lang.grammar import KINDS
from grounding.sim.world import Event, state_from_array
from grounding.sim.worlds import tiny

CORPUS = CorpusConfig(world="tiny", episodes=40, min_len=5, max_len=12, held_out=0.25)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return generate_pair(CORPUS, 0, tmp_path_factory.mktemp("h1") / "data")


@pytest.fixture(scope="module")
def model(data):
    torch.manual_seed(0)
    v = len(load_lang(data).words)
    return LanguageModel(v, ModelConfig(layers=2, width=16, heads=2, context=512)).eval()


def test_states_at_every_sentence_end_and_layer(data, model):
    h, pos = sentence_states(data, model, np.arange(5))
    s = load_lang(data)
    stop = s.words.index("<.>")
    assert h.shape[:2] == (3, len(pos))  # input embedding and 2 layers
    assert (s.tokens[pos] == stop).all()


def test_the_true_next_sentence_is_always_a_candidate(data):
    world = tiny()
    render = Renderer(world, data)
    labels = load_lang_labels(data)
    s = load_lang(data)
    starts = labels.sentences[:, 4]
    points = boundaries(data, np.arange(len(s.episode_start)))
    assert points
    for _, end, state in points:
        # The next sentence's tokens, read from the stream.
        row = np.searchsorted(starts, end + 1)
        assert labels.sentences[row, 2] == KINDS.index("event")
        stop = s.words.index("<.>")
        nxt_end = end + 1 + int(np.flatnonzero(s.tokens[end + 1 :] == stop)[0])
        true_next = s.tokens[end + 1 : nxt_end + 1]
        cands = [render.event(e) for e in next_events(world, state_from_array(world, state))]
        assert any(np.array_equal(c, true_next) for c in cands)


def test_next_sentence_probabilities_are_a_distribution_over_single_tokens(data, model):
    prefix = load_lang(data).tokens[:20]
    v = len(load_lang(data).words)
    lp = next_sentence_logprobs(model, prefix, [np.array([t]) for t in range(v)])
    assert np.isclose(np.exp(lp).sum(), 1, atol=1e-5)


def test_a_drop_renders_with_its_break_sentence(data):
    world = tiny()
    render = Renderer(world, data)
    words = load_lang(data).words
    breaks = [words[t] for t in render.breaks(0)]
    assert breaks[-1] == "<.>" and len(breaks) == 4  # glass break -now <.>
    drop = [words[t] for t in render.event(Event("drop", 0, obj=0, place=1))]
    assert drop[-1] == "<.>"


def test_a_linear_probe_reads_a_linear_fact_and_not_noise():
    rng = np.random.default_rng(0)
    x = torch.randn(600, 8, generator=torch.Generator().manual_seed(0))
    y = (x[:, 0] > 0).numpy().astype(int)
    noise = rng.integers(2, size=600)
    cfg = H1Config(linear_iters=50)
    assert linear_probe(x[:400], y[:400], x[400:], y[400:], cfg, 0) > 0.95
    assert linear_probe(x[:400], noise[:400], x[400:], noise[400:], cfg, 0) < 0.65


def test_facts_cover_every_part_of_the_state(data):
    world = tiny()
    states = load_lang_labels(data).states[:50]
    facts = fact_values(world, states)
    assert set(facts) == {
        "A place",
        "B place",
        "A hungry",
        "B hungry",
        "glass location",
        "stone location",
    }
    assert all(len(v) == 50 for v in facts.values())


def test_total_variation_between_next_event_distributions():
    from fractions import Fraction

    from grounding.analysis.h1 import _tv

    half = Fraction(1, 2)
    assert _tv({"a": half, "b": half}, {"a": half, "b": half}) == 0
    assert _tv({"a": half, "b": half}, {"a": Fraction(1)}) == 0.5
    assert _tv({"a": Fraction(1)}, {"b": Fraction(1)}) == 1
