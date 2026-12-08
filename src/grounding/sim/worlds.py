"""Named world specs."""

from dataclasses import replace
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


def lured(weight: Fraction | int | str = 3, drop: tuple[str, ...] = ()) -> World:
    """The pilot world with the places' mirror strongly broken (experiment log, entry 84).

    In the pilot the path's mirror (river <-> hill, bush <-> cave) is broken only by feeding at
    the bush; its violation rate is about 7%, and the alignment confused it. Here both agents
    are also ``weight`` times as likely to choose moving to the river or the cave. The mirror
    would put that preference at the hill and the bush, so it is broken by every move, not only
    through hunger: its violation rate is about 25% at weight 3. Both agents get the same
    preference, so the agent swap stays an exact symmetry.

    ``drop`` leaves objects out by name, for testing the overlap sweep's method on a world derived
    from the pilot (technical decision 35), never on a main world.
    """
    w = Fraction(weight)
    base = pilot()
    keep = [i for i, n in enumerate(base.objects) if n not in drop]
    if len(keep) + len(drop) != len(base.objects):
        raise ValueError(f"unknown object in drop={drop!r}")
    return World(
        agents=base.agents,
        places=base.places,
        edges=base.edges,
        objects=tuple(base.objects[i] for i in keep),
        fragile=frozenset(j for j, i in enumerate(keep) if i in base.fragile),
        edible=frozenset(j for j, i in enumerate(keep) if i in base.edible),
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


def ring(
    mirror: Fraction | int | str = 1,
    agent: Fraction | int | str = 1,
    mirror_flow: Fraction | int | str = 1,
    takes: tuple[Fraction | int | str, ...] = (),
    drops: tuple[Fraction | int | str, ...] = (),
    hunger: Fraction | int | str = Fraction(1, 5),
    drop: tuple[str, ...] = (),
    feeding: bool = True,
    breaking: bool = True,
    extra_place: bool = False,
) -> World:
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
    - ``mirror_flow``: both agents, when leaving the meadow, prefer the ford, and when leaving the
      tower, prefer the well, by this weight: a drift one way round the ring. The mirror would send
      it the other way, so it is broken, through the dynamics alone; how often the meadow and the
      tower are visited is meant to stay equal (checked by computation, not assumed).
    - ``takes``: how readily each object (jar, pear, bead, pin) is taken, relative to 1. Unequal
      weights for the bead and the pin break the object swap, and tell the objects apart by their
      rules, as the symmetry-free world needs (decision 26).
    - ``drops``: how readily each object is dropped by its carrier, relative to 1; sets how long
      each is carried, a stronger way to tell objects apart than ``takes``.
    - ``hunger``: the chance per step that an agent gets hungry (1/5 by default, as in the pilot);
      higher makes eating, and so the edible object and the feeding place, matter more often.

    For the overlap sweep (H4), where the two streams come from worlds that differ:

    - ``drop``: objects left out of this world, by name (e.g. ``("pin",)``).
    - ``feeding=False``: no feeding at the well, so no "eat at the well" events. Without it the ring
      has all its rotations and reflections as symmetries of the places.
    - ``breaking=False``: the jar no longer breaks when dropped, so no "breaks" events.
    - ``extra_place``: a fifth place, the cairn, reached only from the ford (on the mirror's axis,
      so the mirror is kept).
    """
    habits = []
    if Fraction(mirror) != 1:
        habits += [Habit(agent=a, place=MEADOW, weight=Fraction(mirror)) for a in (0, 1)]
    if Fraction(agent) != 1:
        habits.append(Habit(agent=0, place=FORD, weight=Fraction(agent)))
    if Fraction(mirror_flow) != 1:
        for a in (0, 1):
            habits.append(Habit(agent=a, place=FORD, weight=Fraction(mirror_flow), origin=MEADOW))
            habits.append(Habit(agent=a, place=WELL, weight=Fraction(mirror_flow), origin=TOWER))
    names = ("jar", "pear", "bead", "pin")
    keep = [i for i, n in enumerate(names) if n not in drop]
    if len(keep) + len(drop) != len(names):
        raise ValueError(f"unknown object in drop={drop!r}")
    places, edges = RING_PLACES, ((WELL, MEADOW), (MEADOW, FORD), (FORD, TOWER), (TOWER, WELL))
    if extra_place:
        places, edges = places + ("cairn",), edges + ((FORD, 4),)
    takes = tuple(Fraction(t) for t in takes)
    drops = tuple(Fraction(t) for t in drops)
    return World(
        agents=("A", "B"),
        places=places,
        edges=edges,
        objects=tuple(names[i] for i in keep),
        fragile=frozenset(j for j, i in enumerate(keep) if i == JAR and breaking),
        edible=frozenset(j for j, i in enumerate(keep) if i == PEAR),
        feeding=frozenset({WELL}) if feeding else frozenset(),
        habits=tuple(habits),
        takes=tuple(takes[i] for i in keep) if takes else (),
        drops=tuple(drops[i] for i in keep) if drops else (),
        hunger=Fraction(hunger),
    )


def calibration() -> World:
    """The calibration world (decision 33): built separately from the ring and the pilot, used
    only to check the frozen method before the main conditions.

    Four places in a Y: the square at the centre, joined to the orchard, the quay and the forge.
    Feeding at the orchard leaves one symmetry of the places, the quay with the forge. Three
    objects: the lamp breaks when dropped, the plum can be eaten, the key does neither. Two
    interchangeable agents.
    """
    return World(
        agents=("A", "B"),
        places=("square", "orchard", "quay", "forge"),
        edges=((0, 1), (0, 2), (0, 3)),
        objects=("lamp", "plum", "key"),
        fragile=frozenset({0}),
        edible=frozenset({1}),
        feeding=frozenset({1}),
    )


def scrambled(base: str = "ring", **args) -> World:
    """The scrambled-world control (proposal, Controls; technical decision 38): the same entities
    as the named ``base`` world (built with ``args``), with its causal rules randomised.

    Every consequence is drawn with a rate shared by all entities, matched to the base world's own
    rules on average (``grounding.sim.world``): any place can be reached from any other, any
    dropped object may break, and a hungry agent may eat anywhere or eat anything it holds.
    Preferences that single out an entity (habits, ``takes``, ``drops``) are removed, so every
    relabelling of the agents, of the objects and of the places is a symmetry.
    """
    if base == "scrambled":
        raise ValueError("the base of a scrambled world can't itself be scrambled")
    return replace(make_world(base, **args), scramble=True, habits=(), takes=(), drops=())


def rehearsal() -> World:
    """The rehearsal world: built to the main worlds' size and make-up, but to a different shape and
    with different things, to check before registration that the frozen method copes with a world of
    that size (its cost, its screen of candidate readings, its accuracy). Used for nothing else.

    Four places in a diamond: the barn joined to the mill and the bridge, the mill and the bridge
    joined to each other, and both joined to the pond; feeding at the barn. Four objects: the vase
    breaks when dropped, the bread can be eaten, the coin and the bell have identical roles. Two
    interchangeable agents. Its automorphisms: the agent swap, the mill-bridge mirror and the
    coin-bell swap, in every combination.
    """
    barn, mill, bridge, pond = range(4)
    return World(
        agents=("A", "B"),
        places=("barn", "mill", "bridge", "pond"),
        edges=((barn, mill), (barn, bridge), (mill, bridge), (mill, pond), (bridge, pond)),
        objects=("vase", "bread", "coin", "bell"),
        fragile=frozenset({0}),
        edible=frozenset({1}),
        feeding=frozenset({barn}),
    )


def calibration_b() -> World:
    """The second calibration world (technical decision 61): built new when the method was rebuilt
    after the first calibration world had been used, to check the frozen exact method before the
    main conditions. Used for nothing else.

    Five places, a path with a branch: the forest and the lake both joined to the camp, the camp
    to the field, the field to the farm; feeding at the farm. That leaves one symmetry of the
    places, the forest with the lake. Three objects: the bottle breaks when dropped, the egg can
    be eaten, the ball does neither. Two interchangeable agents.
    """
    forest, camp, field, farm, lake = range(5)
    return World(
        agents=("A", "B"),
        places=("forest", "camp", "field", "farm", "lake"),
        edges=((forest, camp), (camp, field), (field, farm), (camp, lake)),
        objects=("bottle", "egg", "ball"),
        fragile=frozenset({0}),
        edible=frozenset({1}),
        feeding=frozenset({farm}),
    )


def rehearsal_b() -> World:
    """The second rehearsal world (technical decision 61): built to the main worlds' size and make-
    up but to a shape no other world has, because the first rehearsal world was used to develop
    the exact method. It checks the frozen method's cost and reading at that size before
    registration. Used for nothing else.

    Four places in a triangle with a tail: the dairy joined to the market, and the market, the
    chapel and the tavern joined to each other; feeding at the dairy. Four objects: the cup
    breaks when dropped, the cake can be eaten, the button and the medal have identical roles.
    Two interchangeable agents. Its automorphisms: the agent swap, the chapel-tavern mirror and
    the button-medal swap, in every combination.
    """
    dairy, market, chapel, tavern = range(4)
    return World(
        agents=("A", "B"),
        places=("dairy", "market", "chapel", "tavern"),
        edges=((dairy, market), (market, chapel), (market, tavern), (chapel, tavern)),
        objects=("cup", "cake", "button", "medal"),
        fragile=frozenset({0}),
        edible=frozenset({1}),
        feeding=frozenset({dairy}),
    )


WORLDS = {
    "pilot": pilot,
    "lured": lured,
    "tiny": tiny,
    "ring": ring,
    "calibration": calibration,
    "scrambled": scrambled,
    "rehearsal": rehearsal,
    "calibration-b": calibration_b,
    "rehearsal-b": rehearsal_b,
}


def make_world(name: str, **args) -> World:
    """Build a named world, e.g. ``make_world("pilot", habit="5/4")``."""
    if name not in WORLDS:
        raise ValueError(f"unknown world {name!r}; expected one of {sorted(WORLDS)}")
    return WORLDS[name](**args)
