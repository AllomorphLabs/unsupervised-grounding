"""Named world specs."""

from fractions import Fraction

from grounding.sim.world import Habit, World

PLACES = ("river", "bush", "cave", "hill")
RIVER, BUSH, CAVE, HILL = range(4)
GLASS, STONE, APPLE = range(3)


def pilot(habit: Fraction | int | str | None = None, feeding: bool = True) -> World:
    """The pilot world: two interchangeable agents, distinguishable objects and places.

    Places lie on a path, river - bush - cave - hill. On its own the path has a
    mirror symmetry; feeding at the bush breaks it. The objects differ in
    their rules: glass breaks when dropped, the apple can be eaten, the stone
    does neither.

    ``habit`` gives agent A that many times the usual preference for going to
    the river, breaking the agent symmetry. Pass a ``Fraction`` or a string
    such as ``"5/4"`` for graded habits; a float would not be exact.
    ``habit=1`` keeps the symmetry. ``feeding=False`` removes feeding
    at the bush, restoring the mirror symmetry of the places.
    """
    return World(
        agents=("A", "B"),
        places=PLACES,
        edges=((RIVER, BUSH), (BUSH, CAVE), (CAVE, HILL)),
        objects=("glass", "stone", "apple"),
        fragile=frozenset({GLASS}),
        edible=frozenset({APPLE}),
        feeding=frozenset({BUSH}) if feeding else frozenset(),
        habits=() if habit is None else (Habit(agent=0, place=RIVER, weight=Fraction(habit)),),
    )


def lured(weight: Fraction | int | str = 3) -> World:
    """The pilot world with the places' mirror strongly broken (experiment log, entry 84).

    In the pilot the path's mirror (river <-> hill, bush <-> cave) is broken only by feeding at
    the bush; its violation rate is about 7%, and the alignment confused it. Here both agents
    are also ``weight`` times as likely to choose moving to the river or the cave. The mirror
    would put that preference at the hill and the bush, so it is broken by every move, not only
    through hunger: its violation rate is about 25% at weight 3. Both agents get the same
    preference, so the agent swap stays an exact symmetry.
    """
    w = Fraction(weight)
    base = pilot()
    return World(
        agents=base.agents,
        places=base.places,
        edges=base.edges,
        objects=base.objects,
        fragile=base.fragile,
        edible=base.edible,
        feeding=base.feeding,
        habits=tuple(
            Habit(agent=a, place=p, weight=w)
            for a in range(len(base.agents))
            for p in (RIVER, CAVE)
        ),
    )


def tiny(habit: Fraction | int | str | None = None) -> World:
    """A cut-down pilot world for fast tests: three places, glass and stone.

    Places lie on a path, river - bush - cave, with feeding at the river to
    break the mirror. Its symmetry group is the agent swap, as in the pilot.
    ``habit`` works as in ``pilot``.
    """
    return World(
        agents=("A", "B"),
        places=PLACES[:3],
        edges=((RIVER, BUSH), (BUSH, CAVE)),
        objects=("glass", "stone"),
        fragile=frozenset({GLASS}),
        feeding=frozenset({RIVER}),
        habits=() if habit is None else (Habit(agent=0, place=RIVER, weight=Fraction(habit)),),
    )


RING_PLACES = ("well", "meadow", "ford", "tower")
WELL, MEADOW, FORD, TOWER = range(4)
JAR, PEAR, BEAD, PIN = range(4)


def ring(mirror: Fraction | int | str = 1, agent: Fraction | int | str = 1) -> World:
    """The main conditions' base world (technical decision 33), built new, not from the pilot.

    Four places on a ring, well - meadow - ford - tower - well, with feeding at the well. The
    ring's only remaining symmetry is the mirror through the well and the ford, which swaps the
    meadow and the tower. Four objects: the jar breaks when dropped, the pear can be eaten, and
    the bead and the pin have identical roles. Two interchangeable agents. Its automorphism group
    has 8 elements: the agent swap, the place mirror and the object swap, in every combination.

    Switches, each breaking one symmetry and keeping the others (pass a ``Fraction`` or a string
    such as ``"5/4"``; 1 keeps the symmetry exact):

    - ``mirror``: both agents prefer moving to the meadow by this weight, breaking the mirror; the
      same preference for both keeps the agent swap.
    - ``agent``: agent A prefers moving to the ford by this weight, breaking the agent swap; the
      ford lies on the mirror's axis, so the mirror is kept.
    """
    habits = []
    if Fraction(mirror) != 1:
        habits += [Habit(agent=a, place=MEADOW, weight=Fraction(mirror)) for a in (0, 1)]
    if Fraction(agent) != 1:
        habits.append(Habit(agent=0, place=FORD, weight=Fraction(agent)))
    return World(
        agents=("A", "B"),
        places=RING_PLACES,
        edges=((WELL, MEADOW), (MEADOW, FORD), (FORD, TOWER), (TOWER, WELL)),
        objects=("jar", "pear", "bead", "pin"),
        fragile=frozenset({JAR}),
        edible=frozenset({PEAR}),
        feeding=frozenset({WELL}),
        habits=tuple(habits),
    )


WORLDS = {"pilot": pilot, "lured": lured, "tiny": tiny, "ring": ring}


def make_world(name: str, **args) -> World:
    """Build a named world, e.g. ``make_world("pilot", habit="5/4")``."""
    if name not in WORLDS:
        raise ValueError(f"unknown world {name!r}; expected one of {sorted(WORLDS)}")
    return WORLDS[name](**args)
