"""The main conditions' base world and its switches (decision 33): structure only, so these run in
seconds; the symmetry tables are computed by scripts/worlds/."""

from fractions import Fraction

import numpy as np
import pytest

from grounding.sim.world import AT, Event, State, actions, sample_initial, step
from grounding.sim.worlds import BEAD, FORD, MEADOW, PIN, WELL, calibration, make_world, ring


def test_base_world_layout():
    w = ring()
    assert w.places == ("well", "meadow", "ford", "tower")
    assert w.neighbours[WELL] == (1, 3) and w.neighbours[FORD] == (1, 3)
    assert w.objects == ("jar", "pear", "bead", "pin")
    assert (
        w.fragile == frozenset({0})
        and w.edible == frozenset({1})
        and w.feeding == frozenset({WELL})
    )
    assert w.habits == () and w.takes == ()


def test_switches_set_only_their_habit():
    m = ring(mirror="3/2")
    assert {(h.agent, h.place, h.weight) for h in m.habits} == {
        (0, MEADOW, Fraction(3, 2)),
        (1, MEADOW, Fraction(3, 2)),
    }
    a = ring(agent=2)
    assert [(h.agent, h.place, h.weight) for h in a.habits] == [(0, FORD, 2)]


def test_takes_weight_the_take_action():
    w = ring(takes=(1, 1, 3, 1))
    s = State(pos=(WELL, WELL), hungry=(False, False), loc=((AT, WELL),) * 4)
    weights = {e.obj: wt for e, wt in actions(w, s, 0) if e.verb == "take"}
    assert weights == {0: 1, 1: 1, BEAD: 3, PIN: 1}


def test_overlap_switches():
    no_pin = ring(drop=("pin",), takes=(1, 2, 3, 4))
    assert no_pin.objects == ("jar", "pear", "bead") and no_pin.takes == (1, 2, 3)
    no_jar = ring(drop=("jar",))
    assert (
        no_jar.objects == ("pear", "bead", "pin")
        and no_jar.fragile == frozenset()
        and no_jar.edible == {0}
    )
    assert ring(feeding=False).feeding == frozenset()
    assert ring(breaking=False).fragile == frozenset()
    cairn = ring(extra_place=True)
    assert cairn.places[-1] == "cairn" and cairn.neighbours[4] == (FORD,)
    with pytest.raises(ValueError):
        ring(drop=("spoon",))


def test_worlds_run():
    for w in (
        ring(),
        ring(drop=("bead",)),
        ring(extra_place=True),
        calibration(),
        make_world("ring", mirror=3),
    ):
        rng = np.random.default_rng(0)
        s = sample_initial(w, rng)
        for _ in range(50):
            e, s = step(w, s, rng)
            assert isinstance(e, Event)


def test_drops_weight_the_drop_action():
    from grounding.sim.world import HELD

    w = ring(drops=(1, 1, 1, 4))
    s = State(pos=(WELL, WELL), hungry=(False, False), loc=((AT, WELL),) * 3 + ((HELD, 0),))
    weights = {e.verb: wt for e, wt in actions(w, s, 0) if e.verb == "drop"}
    assert weights == {"drop": 4}
    assert ring(drop=("bead",), drops=(1, 2, 3, 4)).drops == (1, 2, 4)
