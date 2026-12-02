"""The grammar-only control (technical decision 39): syntax kept, words random."""

from collections import Counter

import numpy as np
import pytest

from grounding.analysis.labels import load_key
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.data.load import load_lang
from grounding.render.lang.control import VERB, frame, grammar_only, stem_kinds
from grounding.render.lang.grammar import Language, make_vocab
from grounding.sim.world import sample_initial, step
from grounding.sim.worlds import pilot

CFG = dict(world="tiny", episodes=200, min_len=5, max_len=15, held_out=0.2, recap=0.2)


@pytest.fixture(scope="module")
def rendered():
    world = pilot()
    rng = np.random.default_rng(0)
    vocab = make_vocab(world, rng)
    lang = Language(world, vocab)
    sentences = []
    for _ in range(300):
        s = start = sample_initial(world, rng)
        steps = []
        for _ in range(20):
            e, s = step(world, s, rng)
            steps.append((e, s))
        sentences += lang.episode(start, steps, rng)
    out = grammar_only(sentences, world, vocab, np.random.default_rng(1))
    return world, vocab, sentences, out


def test_frames_and_suffixes_are_kept(rendered):
    world, vocab, before, after = rendered
    kinds = stem_kinds(world, vocab)
    assert len(after) == len(before)
    for a, b in zip(after, before, strict=True):
        assert frame(a, kinds) == frame(b, kinds)


def test_word_frequencies_are_kept(rendered):
    world, vocab, before, after = rendered
    kinds = stem_kinds(world, vocab)
    count = lambda ss: Counter(m for s in ss for m in s if not m.startswith("-"))  # noqa: E731
    b, a = count(before), count(after)
    for stem, n in b.items():
        assert abs(a[stem] - n) < 5 * np.sqrt(n) + 5, (kinds[stem], n, a[stem])


def test_words_are_redrawn_independently_of_the_world(rendered):
    world, vocab, before, after = rendered
    kinds = stem_kinds(world, vocab)
    nouns = [
        (m, n)
        for a, b in zip(after, before, strict=True)
        for m, n in zip(a, b, strict=True)
        if not m.startswith("-") and kinds[m] != VERB
    ]
    # The redrawn noun is no more likely to be the original than its frequency says.
    same = np.mean([m == n for m, n in nouns])
    assert 0.2 < same < 0.5


def test_same_seed_same_stream_and_the_key_says_so(tmp_path):
    cfg = CorpusConfig(**CFG, grammar_only=True)
    a = load_lang(generate_pair(cfg, 0, tmp_path / "a"))
    b = load_lang(generate_pair(cfg, 0, tmp_path / "b"))
    assert np.array_equal(a.tokens, b.tokens)
    assert load_key(tmp_path / "a")["lang"]["control"] == "grammar-only"


def test_only_the_stems_differ_from_the_ordinary_stream(tmp_path):
    plain = generate_pair(CorpusConfig(**CFG), 0, tmp_path / "plain")
    ctrl = generate_pair(CorpusConfig(**CFG, grammar_only=True), 0, tmp_path / "ctrl")
    p, c = load_lang(plain), load_lang(ctrl)
    assert p.tokens.shape == c.tokens.shape
    assert np.array_equal(p.episode_start, c.episode_start)
    words = p.words
    stems = np.array([not (w.startswith("-") or w.startswith("<")) for w in words])
    differ = p.tokens != c.tokens
    assert not differ[~stems[p.tokens]].any()  # suffixes and markers untouched
    assert differ.mean() > 0.1
