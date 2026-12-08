"""The cipher control's mock-up (technical decision 27)."""

import numpy as np

from grounding.align.cipher import (
    CipherConfig,
    bigram,
    make_cipher_pair,
    ngram,
    run_cipher,
    score,
    sentences,
    symmetry_keys,
)
from grounding.data.config import CorpusConfig
from grounding.data.tokens import STOP
from grounding.sim.worlds import tiny

CORPUS = CorpusConfig(world="tiny", episodes=1, min_len=10, max_len=30)
CFG = CipherConfig(episodes=80, iters=30, restarts=4)


def test_the_cipher_is_a_substitution_of_an_independent_stream():
    pair = make_cipher_pair(tiny(), CORPUS, CFG, 0)
    assert len(pair.plain) == len(pair.cipher) == CFG.episodes
    assert sorted(pair.key) == list(range(len(pair.words)))
    assert [len(e) for e in pair.plain] != [len(e) for e in pair.cipher]
    # Undoing the key gives a stream with the plain stream's statistics.
    start, trans = bigram(pair.plain, len(pair.words), 0.0)
    decoded = [pair.key[e] for e in pair.cipher]
    for e in decoded:
        assert (trans[e[:-1], e[1:]] > 0).all()


def test_the_true_key_scores_perfectly_and_symmetries_are_forgiven():
    pair = make_cipher_pair(tiny(), CORPUS, CFG, 0)
    syms = symmetry_keys(tiny(), pair.words, pair.stems)
    assert len(syms) == 2  # tiny's agent swap
    stop = pair.words.index(STOP)
    perfect = score(pair.key, pair.key, syms, pair.cipher, stop)
    assert perfect["tokens"] == perfect["sentences"] == 1
    swapped = syms[1][pair.key]
    s = score(swapped, pair.key, syms, pair.cipher, stop)
    assert s["tokens"] < 1 and s["tokens_up_to_symmetry"] == 1
    assert s["sentences"] < 1 and s["sentences_up_to_symmetry"] == 1


def test_one_wrong_word_spoils_exactly_its_sentences():
    pair = make_cipher_pair(tiny(), CORPUS, CFG, 0)
    stop = pair.words.index(STOP)
    syms = symmetry_keys(tiny(), pair.words, pair.stems)
    found = pair.key.copy()
    code_stop = int(np.flatnonzero(pair.key == stop)[0])
    a, b = [c for c in range(len(found)) if c != code_stop][:2]
    found[[a, b]] = found[[b, a]]  # two code tokens' readings exchanged
    sents = sentences(pair.cipher, code_stop)
    touched = np.mean([np.isin(s, [a, b]).any() for s in sents])
    s = score(found, pair.key, syms, pair.cipher, stop)
    assert np.isclose(s["sentences"], 1 - touched)
    assert sum(len(x) for x in sents) == sum(len(e) - 1 for e in pair.cipher)


def test_decipherment_recovers_most_of_the_stream():
    out = run_cipher(tiny(), CORPUS, CFG, 0)
    best = max(r["loglik"] for r in out["restarts"])
    assert out["restarts"][out["selected"]]["loglik"] == best
    assert out["result"]["tokens_up_to_symmetry"] > 0.8
    assert out["result"]["sentences_up_to_symmetry"] > 0.5
    assert out["held_out_episodes"] == round(CFG.held_out * CFG.episodes)
    assert np.isfinite(best)


def test_the_trigram_is_a_proper_chain_and_order_2_is_the_bigram():
    pair = make_cipher_pair(tiny(), CORPUS, CFG, 0)
    v = len(pair.words)
    lm = ngram(pair.plain, v, CFG)
    assert np.isclose(lm.start.sum(), 1)
    rows = lm.trans.sum(1)
    assert np.allclose(rows[rows > 0], 1)
    assert len(lm.start) > v  # pairs of tokens, not tokens
    two = ngram(pair.plain, v, CipherConfig(order=2))
    start, trans = bigram(pair.plain, v, CFG.smooth)
    assert np.array_equal(two.trans, trans) and np.array_equal(two.cur, np.arange(v))


def test_a_main_condition_cipher_is_registered_and_seeded_from_its_own_namespace():
    from pathlib import Path

    from grounding.align.cipher import cipher_condition
    from grounding.data.config import CorpusConfig
    from grounding.runs.conditions import CONDITIONS

    path = Path(__file__).resolve().parents[2] / "configs" / "conditions" / "cipher.yaml"
    corpus = CorpusConfig.from_yaml(path)
    assert cipher_condition(path, corpus) == "cipher" and CONDITIONS["cipher"] is True
    assert corpus.pair_root(0) != 0 and corpus.pair_root(0) == corpus.pair_root(0)
    dev = CorpusConfig(world="tiny", episodes=1)
    assert cipher_condition(Path("configs/pilot-lured.yaml"), dev) == "pilot-lured-cipher"
