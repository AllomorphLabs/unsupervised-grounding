"""Names assigned class by class (class_kinds): every such matching is an ordinary matching,
and each language class's words name things of one structural kind (tiny pair, CPU)."""

from dataclasses import replace

from grounding.align.decipher import GridDecipherer
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401


def test_class_kinds_keep_classes_within_kinds(pair):  # noqa: F811
    plain = GridDecipherer(pair, TINY, "cpu")
    D = GridDecipherer(pair, replace(TINY, class_kinds=True), "cpu")
    allm, ck = set(plain.matchings()), D.matchings()
    assert ck and set(ck) <= allm
    groups = D.thing_groups()
    assert sorted(i for g in groups for i in g) == list(range(len(D.units.things)))
    slot_group = {i: k for k, g in enumerate(groups) for i in g}
    for m in ck:
        for c in D.classes.classes:
            slots = [i for i, w in enumerate(m.things) if w in c]
            assert len({slot_group[i] for i in slots}) <= 1  # a class never spans two kinds
