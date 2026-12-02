"""The rehearsal world, and glosses for every world's concepts."""

from grounding.render.lang.vocab import load_glosses
from grounding.sim.symmetry import automorphisms
from grounding.sim.worlds import WORLDS, make_world, rehearsal


def test_every_world_concept_has_english_glosses():
    # The 3-edit rule against a word's English meaning can only be checked if the meaning's
    # English words are known.
    glosses = load_glosses()
    for name in ("pilot", "calibration", "ring", "rehearsal"):
        w = make_world(name)
        for concept in w.objects + w.places:
            assert glosses.get(concept), f"{name}: no glosses for {concept!r}"
    w = make_world("ring", extra_place=True)
    assert glosses.get(w.places[-1])


def test_rehearsal_world_has_the_main_worlds_make_up():
    w, base = rehearsal(), make_world("ring")
    assert (len(w.agents), len(w.places), len(w.objects)) == (2, 4, 4)
    assert (len(w.fragile), len(w.edible), len(w.feeding)) == (
        len(base.fragile),
        len(base.edible),
        1,
    )
    assert set(w.places).isdisjoint(base.places) and set(w.objects).isdisjoint(base.objects)
    assert "rehearsal" in WORLDS


def test_rehearsal_world_symmetry_group():
    group = automorphisms(rehearsal())
    assert len(group) == 8
