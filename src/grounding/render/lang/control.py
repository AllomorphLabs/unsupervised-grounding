"""The grammar-only control (proposal, Controls; technical decision 39): the invented language's
syntax with random words and no world behind it.

A grammar-only stream starts as an ordinary language stream, rendered from a world's episodes,
and then every stem is replaced, independently, by a random stem of the same kind:

- an agent, object or place stem by a stem of the same kind, drawn with the frequency that kind's
  stems have in the whole stream, so word frequencies are kept;
- a verb by a verb seen in the same sentence frame (the sentence with its stems blanked out, its
  suffixes kept), drawn with its frequency in that frame, so every sentence stays grammatical.

Suffixes, sentence lengths, sentence order and episode boundaries are untouched. Each sentence's
words are drawn on their own, so nothing in a sentence says anything about the world's state, or
about any other sentence. The stream's hidden labels stay those of the episodes it was rendered
from, which is what the H1 state probes are scored against: on this stream they should be at
chance.
"""

from collections import Counter
from collections.abc import Sequence

import numpy as np

from grounding.render.lang.grammar import VERBS, Sentence
from grounding.render.lang.vocab import Vocab
from grounding.sim.world import World

VERB = "verb"


def stem_kinds(world: World, vocab: Vocab) -> dict[str, str]:
    """Each stem's kind: ``agent``, ``object``, ``place`` or ``verb``."""
    kinds = {}
    for kind, names in (
        ("agent", world.agents),
        ("object", world.objects),
        ("place", world.places),
        (VERB, VERBS),
    ):
        for n in names:
            kinds[vocab.stems[n]] = kind
    return kinds


def frame(sentence: Sentence, kinds: dict[str, str]) -> tuple[str, ...]:
    """The sentence with each stem replaced by its kind; suffixes (``-...``) kept."""
    return tuple(m if m.startswith("-") else kinds[m] for m in sentence)


class _Draw:
    """Draws from fixed counts, in a fixed order, so the stream depends only on the seed."""

    def __init__(self, counts: Counter):
        self.items = sorted(counts)
        p = np.array([counts[i] for i in self.items], dtype=float)
        self.p = p / p.sum()

    def __call__(self, rng: np.random.Generator) -> str:
        return self.items[rng.choice(len(self.items), p=self.p)]


def grammar_only(
    sentences: Sequence[Sentence], world: World, vocab: Vocab, rng: np.random.Generator
) -> list[Sentence]:
    """Replace every stem of ``sentences`` at random, keeping kinds, frequencies and frames."""
    kinds = stem_kinds(world, vocab)
    by_kind: dict[str, Counter] = {}
    by_frame: dict[tuple[str, ...], Counter] = {}
    for s in sentences:
        f = frame(s, kinds)
        for m in s:
            if m.startswith("-"):
                continue
            if kinds[m] == VERB:
                by_frame.setdefault(f, Counter())[m] += 1
            else:
                by_kind.setdefault(kinds[m], Counter())[m] += 1
    nouns = {k: _Draw(c) for k, c in by_kind.items()}
    verbs = {f: _Draw(c) for f, c in by_frame.items()}

    def redraw(m: str, f: tuple[str, ...]) -> str:
        if m.startswith("-"):
            return m
        return verbs[f](rng) if kinds[m] == VERB else nouns[kinds[m]](rng)

    out = []
    for s in sentences:
        f = frame(s, kinds)
        out.append(tuple(redraw(m, f) for m in s))
    return out
