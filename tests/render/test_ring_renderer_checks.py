"""Renderer checks for the main conditions' worlds (proposal, "Renderer checks"; decision 33).

Each of the ring world's three symmetries (agent swap, place mirror, object swap) must survive both
renderers: rendering a relabelled episode gives the original output with only the entities'
words or colours exchanged, so neither renderer can tell the interchangeable entities apart. The
same is checked for the richness ladder's smaller world (no pear) and richer world (a fifth place,
the cairn, off the ford), the near-symmetry worlds (for their unbroken symmetries), the rehearsal
world, and the second calibration and rehearsal worlds (decision 61).
"""

from collections import Counter

import numpy as np
import pytest

from grounding.render.grid.frames import EpisodeRenderer, GridKey, place_cells
from grounding.render.lang.grammar import Language, make_vocab
from grounding.sim.symmetry import Relabel
from grounding.sim.world import sample_initial, step
from grounding.sim.worlds import calibration_b, rehearsal, rehearsal_b, ring


def _symmetries(objects: int, places: int) -> dict[str, Relabel]:
    """The three symmetries, for a ring whose bead and pin are its last two objects and whose
    meadow and tower are places 1 and 3 (a fifth place, if any, lies on the mirror's axis)."""
    obj, plc = tuple(range(objects)), tuple(range(places))
    swap = obj[:-2] + (obj[-1], obj[-2])
    mirror = (0, 3, 2, 1) + plc[4:]
    return {
        "agent swap": Relabel((1, 0), obj, plc),
        "place mirror": Relabel((0, 1), obj, mirror),
        "object swap": Relabel((0, 1), swap, plc),
    }


WORLDS = {
    "base": ring,
    "smaller": lambda: ring(drop=("pear",)),
    "richer": lambda: ring(extra_place=True),
    "flow": lambda: ring(mirror_flow=3),
    "takes": lambda: ring(takes=(1, 1, 10, 1)),
}
# The rehearsal world (a diamond: the mill and the bridge mirror each other; the coin and the bell
# swap) is checked the same way, with its own symmetries.
REHEARSAL = {
    "agent swap": Relabel((1, 0), (0, 1, 2, 3), (0, 1, 2, 3)),
    "place mirror": Relabel((0, 1), (0, 1, 2, 3), (0, 2, 1, 3)),
    "object swap": Relabel((0, 1), (0, 1, 3, 2), (0, 1, 2, 3)),
}
WORLDS["rehearsal"] = rehearsal
# The second rehearsal world (a triangle with a tail: the chapel and the tavern mirror each other;
# the button and the medal swap) and the second calibration world (a branched path: the forest and
# the lake mirror each other; it has no object swap), decision 61.
OWN = {
    "rehearsal": REHEARSAL,
    "rehearsal-b": {
        "agent swap": Relabel((1, 0), (0, 1, 2, 3), (0, 1, 2, 3)),
        "place mirror": Relabel((0, 1), (0, 1, 2, 3), (0, 1, 3, 2)),
        "object swap": Relabel((0, 1), (0, 1, 3, 2), (0, 1, 2, 3)),
    },
    "calibration-b": {
        "agent swap": Relabel((1, 0), (0, 1, 2), (0, 1, 2, 3, 4)),
        "place mirror": Relabel((0, 1), (0, 1, 2), (4, 1, 2, 3, 0)),
    },
}
WORLDS["rehearsal-b"] = rehearsal_b
WORLDS["calibration-b"] = calibration_b
CASES = [(w, s) for w in WORLDS for s in ("agent swap", "place mirror", "object swap")]
CASES = [c for c in CASES if c != ("calibration-b", "object swap")]
# In the flow and takes worlds one symmetry is broken by design; the renderers must keep the others.
CASES = [c for c in CASES if c not in {("flow", "place mirror"), ("takes", "object swap")}]


def _case(world_name: str, name: str):
    world = WORLDS[world_name]()
    if world_name in OWN:
        return world, OWN[world_name][name]
    return world, _symmetries(len(world.objects), len(world.places))[name]


def _trace(world, seed, n=40):
    rng = np.random.default_rng(seed)
    start = s = sample_initial(world, rng)
    steps = []
    for _ in range(n):
        e, s = step(world, s, rng)
        steps.append((e, s))
    return start, steps


@pytest.mark.parametrize("world_name", list(WORLDS))
def test_word_stems_have_one_length(world_name):
    # Interchangeable entities can't be told apart by word length.
    world = WORLDS[world_name]()
    vocab = make_vocab(world, np.random.default_rng(0))
    names = world.agents + world.objects + world.places
    assert len({len(vocab.stems[n]) for n in names}) == 1


@pytest.mark.parametrize(("world_name", "name"), CASES)
def test_language_renderer_keeps_the_symmetry(world_name, name):
    world, r = _case(world_name, name)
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


@pytest.mark.parametrize(("world_name", "name"), CASES)
def test_grid_renderer_keeps_the_symmetry(world_name, name):
    world, r = _case(world_name, name)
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
