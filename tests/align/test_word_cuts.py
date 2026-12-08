"""The word classes' cuts: the first at the largest jump (unchanged), then the next-largest."""

import numpy as np

from grounding.align.words import class_cuts, word_classes
from grounding.data.load import LangStream


def _lang(seed: int = 0) -> LangStream:
    # sentences "<agent> <verb> <place> <.>": agents, verbs and places each a kind of word, where
    # each place follows its own verbs at its own rate, so the kinds are not equally tight
    rng = np.random.default_rng(seed)
    words = ("a0", "a1", "v0", "v1", "v2", "p0", "p1", "p2", "p3", ".")
    toks = []
    for _ in range(4000):
        v = rng.integers(3)
        toks += [rng.integers(2), 2 + v, 5 + min(3, v + rng.integers(2)), 9]
    tokens = np.array(toks, dtype=np.int32)
    starts = np.arange(0, len(tokens), 40)
    return LangStream(tokens, starts, np.zeros(len(starts), dtype=bool), words)


def test_first_cut_is_the_largest_jump():
    lang = _lang()
    first = word_classes(lang)
    h = np.array(first.heights)
    assert first.cut == float(h[int(np.argmax(np.diff(h)))])  # the rule before the fallback
    assert next(class_cuts(lang)) == first


def test_later_cuts_come_in_order_of_jump():
    lang = _lang()
    cuts = list(class_cuts(lang))
    h = np.array(cuts[0].heights)
    gap = {float(h[j]): float(d) for j, d in enumerate(np.diff(h))}
    jumps = [gap[c.cut] for c in cuts]
    assert len(cuts) == len(h) - 1
    assert jumps == sorted(jumps, reverse=True)
