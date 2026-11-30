"""Renderer checks for the main conditions' base world (proposal, "Renderer checks"; decision 33).

Each of the ring world's three symmetries (agent swap, place mirror, object swap) must survive both
renderers: rendering a relabelled episode gives the original output with only the entities'
words or colours exchanged, so neither renderer can tell the interchangeable entities apart.
"""

from collections import Counter

import numpy as np
import pytest

from grounding.render.grid.frames import EpisodeRenderer, GridKey, place_cells
from grounding.render.lang.grammar import Language, make_vocab
from grounding.sim.symmetry import Relabel
from grounding.sim.world import sample_initial, step
from grounding.sim.worlds import ring

SYMMETRIES = {
    "agent swap": Relabel((1, 0), (0, 1, 2, 3), (0, 1, 2, 3)),
    "place mirror": Relabel((0, 1), (0, 1, 2, 3), (0, 3, 2, 1)),
    "object swap": Relabel((0, 1), (0, 1, 3, 2), (0, 1, 2, 3)),
}


@pytest.fixture(scope="module")
def world():
    return ring()


def _trace(world, seed, n=40):
    rng = np.random.default_rng(seed)
    start = s = sample_initial(world, rng)
    steps = []
    for _ in range(n):
        e, s = step(world, s, rng)
        steps.append((e, s))
    return start, steps


def test_word_stems_have_one_length(world):
    # Interchangeable entities can't be told apart by word length.
    vocab = make_vocab(world, np.random.default_rng(0))
    names = world.agents + world.objects + world.places
    assert len({len(vocab.stems[n]) for n in names}) == 1


@pytest.mark.parametrize("name", list(SYMMETRIES))
def test_language_renderer_keeps_the_symmetry(world, name):
    r = SYMMETRIES[name]
    lang = Language(world, make_vocab(world, np.random.default_rng(0)))
    v = lang.vocab.stems
    m = {}
    for names, perm in (
        (world.agents, r.agents),
        (world.objects, r.objects),
        (world.places, r.places),
    ):
        for i, j in enumerate(perm):
            m[v[names[i]]] = v[names[j]]
    for seed in range(5):
        start, steps = _trace(world, seed)
        original = lang.episode(start, steps, np.random.default_rng(seed), recap=0.3)
        moved = lang.episode(
            r.state(start),
            [(r.event(e), r.state(s)) for e, s in steps],
            np.random.default_rng(seed),
            recap=0.3,
        )
        expected = [tuple(m.get(t, t) for t in sent) for sent in original]
        n_intro = len(world.agents) + len(world.objects)
        assert Counter(moved[:n_intro]) == Counter(expected[:n_intro])
        assert moved[n_intro:] == expected[n_intro:]


def _by_patch(world, frame, key):
    """Each patch's contents, by its screen position, ignoring where in the patch things sit."""
    v = frame.reshape(-1, key.channels)
    return {
        key.slot[p]: sorted(
            tuple(np.flatnonzero(v[c])) for c in place_cells(world, p, key) if v[c].any()
        )
        for p in range(len(world.places))
    }


def _relabelled_key(key, r):
    """The key that draws r(x) exactly as ``key`` draws x (each symmetry here is its own
    inverse)."""
    return GridKey(
        tuple(key.slot[r.places[p]] for p in range(len(key.slot))),
        tuple(key.agent[r.agents[a]] for a in range(len(key.agent))),
        tuple(key.obj[r.objects[o]] for o in range(len(key.obj))),
        key.actor,
    )


@pytest.mark.parametrize("name", list(SYMMETRIES))
def test_grid_renderer_keeps_the_symmetry(world, name):
    r = SYMMETRIES[name]
    rng = np.random.default_rng(3)
    for trial in range(10):
        key = GridKey.random(world, rng)
        moved_key = _relabelled_key(key, r)
        states = [sample_initial(world, rng)]
        for _ in range(30):
            states.append(step(world, states[-1], rng)[1])
        a = EpisodeRenderer(world, key, np.random.default_rng(trial))
        b = EpisodeRenderer(world, moved_key, np.random.default_rng(trial))
        fa = [a.start(states[0])] + [a.step(s) for s in states[1:]]
        fb = [b.start(r.state(states[0]))] + [b.step(r.state(s)) for s in states[1:]]
        for x, y in zip(fa, fb, strict=True):
            assert _by_patch(world, x, key) == _by_patch(world, y, moved_key)
