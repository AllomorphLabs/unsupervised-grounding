"""The scrambled-world control (technical decision 38): same entities, no causal structure."""

from fractions import Fraction

import numpy as np
import pytest

from grounding.render.grid.frames import EpisodeRenderer, GridKey, decode
from grounding.sim.symmetry import automorphisms
from grounding.sim.world import (
    AT,
    BROKEN,
    HELD,
    State,
    actions,
    explore,
    sample_initial,
    step,
    transitions,
)
from grounding.sim.worlds import BUSH, CAVE, GLASS, RIVER, STONE, make_world, ring, tiny


@pytest.fixture(scope="module")
def world():
    return make_world("scrambled", base="tiny")


@pytest.fixture(scope="module")
def kernels(world):
    return explore(world)


def state(**kw) -> State:
    s = State(pos=(BUSH, CAVE), hungry=(False, False), loc=((AT, RIVER), (AT, BUSH)))
    return s._replace(**kw)


def test_same_entities_as_its_base():
    base, w = ring(), make_world("scrambled", base="ring")
    assert (w.agents, w.objects, w.places) == (base.agents, base.objects, base.places)
    assert w.scramble and not base.scramble


def test_entity_preferences_are_removed():
    w = make_world("scrambled", base="ring", mirror=3, agent=2, takes=(1, 1, 2, 1))
    assert (w.habits, w.takes, w.drops) == ((), (), ())


def test_every_kernel_is_a_distribution(kernels):
    for k in kernels.values():
        assert sum(k.values()) == 1


def test_every_relabelling_is_a_symmetry(world, kernels):
    # 2 agents, 2 objects and 3 places: 2 * 2 * 6 relabellings, all of them symmetries.
    assert len(automorphisms(world, kernels)) == 24
    assert len(automorphisms(tiny())) == 2


def test_any_place_can_be_reached_and_moves_keep_the_base_rate(world):
    acts = dict(actions(world, state(), 0))
    goes = {e.place: w for e, w in acts.items() if e.verb == "go"}
    assert set(goes) == {RIVER, CAVE}
    # The base path river - bush - cave has a mean of 4/3 neighbours per place.
    assert sum(goes.values()) == Fraction(4, 3)


def test_any_dropped_object_may_break_with_the_shared_chance(world):
    for obj in (GLASS, STONE):
        loc = [(AT, RIVER), (AT, BUSH)]
        loc[obj] = (HELD, 0)
        k = transitions(world, state(loc=tuple(loc)))
        drops = {s.loc[obj]: p for (e, s), p in k.items() if e.verb == "drop"}
        assert drops[(BROKEN, BUSH)] == drops[(AT, BUSH)]  # tiny: one fragile object in two


def test_a_hungry_agent_may_eat_anywhere(world):
    # Feeding is only at the river in tiny; scrambled, the agent at the bush can eat too.
    acts = dict(actions(world, state(hungry=(True, False)), 0))
    eats = [w for e, w in acts.items() if e.verb == "eat"]
    assert eats == [Fraction(1, 3)]  # one feeding place in three


def test_unscrambled_worlds_are_unchanged():
    base = tiny()
    assert base.breakable == base.fragile
    k = transitions(base, state(loc=((HELD, 0), (AT, BUSH))))
    assert all(s.loc[GLASS] == (BROKEN, BUSH) for (e, s), _ in k.items() if e.verb == "drop")


def test_grid_video_draws_every_object_broken(world):
    key = GridKey.random(world, np.random.default_rng(0))
    assert all(b >= 0 for _, b in key.obj)
    rng = np.random.default_rng(1)
    s = sample_initial(world, rng)
    pen = EpisodeRenderer(world, key, rng)
    assert decode(world, pen.start(s), key) == s
    broken = set()
    for _ in range(400):
        e, s = step(world, s, rng)
        assert decode(world, pen.step(s, e.agent), key) == s
        broken |= {o for o, (kind, _) in enumerate(s.loc) if kind == BROKEN}
    assert STONE in broken  # the stone isn't fragile in tiny, but breaks here
