# Main worlds: design note

**Status (30 November):** the structure is decided (technical decision 33): one new base world with
switches, four objects, a separately built calibration world, and an overlap sweep mixing kinds of
difference. The computed symmetries and violation rates go into the pre-registration.

## What the worlds must do

From the proposal (*Experimental design*, *Meaning up to symmetry*, *Controls*, *Analysis plan*):

- **New worlds, not pilot variants.** The method was developed on the pilot world and worlds
  derived from it (decision 28), so nothing the main conditions test may be one of those.
- **Switchable symmetries.** Exact symmetries (interchangeable agents, a mirror-symmetric layout,
  objects with identical roles) that can each be turned on, made near, or broken, one at a time.
- **Computed in advance.** For each world: its automorphism group, each near-symmetry's violation
  rate (primary) and symmetry cost (secondary), and each intervention's registered strength, all
  from the simulator before any model is trained (`sim/symmetry.py` already does this).
- **Survive both renderers.** Each symmetry is checked against the language renderer (word lengths
  and frequencies for interchangeable entities) and the grid renderer (random colours per pair).
- **Cheap enough.** A grid pair currently costs about 13.5 GPU-hours, and the number of candidate
  matchings grows quickly with the number of entities. The pilot world has 2 agents, 3 objects, 4
  places and 24,192 states; the main worlds should stay close to that size.
- **Serve every test:** the state-vector swap-rate test (about 100 pairs), the graded near-symmetry
  test, the interventions, the noise floor, the overlap sweep (H4), the calibration world and the
  controls.

## Proposal: one new base world, with switches

One new world, built from scratch, from which every main condition is made by turning one switch at
a time. A single base keeps the conditions comparable: a difference between two conditions comes
from the switch, not from an unrelated change of world.

**The base world** (names here are internal; the invented language gives each entity a random word):

- **Two interchangeable agents.** An exact symmetry, kept in most conditions so their grid pairs add
  to the pooled swap rate (decision 31).
- **Four places on a ring** (a square), not the pilot's path. One feeding place leaves a single
  exact mirror: the reflection through the feeding place and the place opposite it, which swaps the
  other two places. A new layout and a new symmetry, unlike the pilot's path.
- **Four objects:** one that breaks when dropped, one that can be eaten, and **two with identical
  roles**, an exact object symmetry the pilot didn't have (its objects all differed).
- **The pilot's kinds of event** (go, take, drop, eat, get hungry), so the frozen method's
  machinery applies, but in a new layout with new entities and a new symmetry structure.

So the base has three exact symmetries, which can be switched separately: the agent swap, the place
mirror and the object swap. Checked with `sim/symmetry.py`: its automorphism group has exactly 8
elements, every combination of the three swaps (2 x 2 x 2), and nothing else.

## The conditions made from it

| Condition | Switch | Format | Pairs | Tests |
|---|---|---|---|---|
| Exact symmetries | base world, all three symmetries exact | state vectors | ~100 | swap rate equivalent to 50% (decision 31); mirror swaps places in pairs |
| Near-symmetry ladder | mirror broken by a habit at ~4 strengths, chosen to give violation rates spread over about 1-20% | grid | ~10 each | H3's graded prediction: confusion falls as violation rate rises |
| Interventions | agent swap broken by a habit at ~3 registered strengths, below, near and above the threshold | grid | ~10 each | the confusion disappears above the threshold and nothing else changes |
| Noise floor | all entities told apart, objects included (decision 26) | grid | ~10 | the noise floor for H3 |
| Overlap sweep (H4) | the language and observation streams from worlds that differ: identical; each missing one object; each missing a different event | grid | ~10 per level, ~4 levels | graceful degradation, including two-sided partial overlap |
| Calibration world | a second, separately built world, used only to check the frozen method | grid | ~3-5 | the method transfers before it is frozen |

The ladder and overlap worlds keep the agent swap exact, so they feed the pooled grid swap rate
(about 80 grid swap observations). The interventions break it, so they don't.

Controls run alongside: the co-occurrence control on every condition (about 40 minutes a pair), the
lookup-table control on a subset, and the scrambled-world, grammar-only and cipher controls on the
base world.

## What gets computed before anything runs

For the base world and every switched version:

1. The state space and its kernels (`explore`), and the automorphism group (exhaustive over
   relabellings of agents, places and objects).
2. Every relabelling's violation rate (visit-weighted, with uniform weights as a sensitivity check)
   and symmetry cost (`evidence_rate`).
3. For the ladder and the interventions, the habit weights that give the target violation rates.
4. Renderer checks: interchangeable entities get word forms of matched length and frequency, and
   random colours per pair in grid video.

All of it is deterministic and runs on the CPU in minutes, so the full table can go into the
pre-registration.

## Questions settled (30 November)

1. One base world with switches, plus the calibration world as a second, unrelated world.
2. Four objects (129,024 states).
3. The pilot's kinds of event, in a new layout with new entities and a new symmetry structure. The calibration world tests transfer.
4. The overlap sweep mixes kinds of difference: missing objects, missing events and an extra place.

## Original questions

1. **One base world, or several unrelated worlds?** The note proposes one base with switches, for
   comparability. Several unrelated worlds would show generality but confound each comparison with
   the change of world. A middle way: one base for the main tests, plus the calibration world as a
   second, unrelated one.
2. **Size.** Measured: with four objects (breakable, edible, two identical) the base world has
   129,024 states, 5.3 times the pilot's 24,192; with three (breakable and two identical, no edible
   object) it has 20,480, about the pilot's size. Both have the same 8 symmetries. Four objects keep
   eating and so hunger-driven events; three are cheaper but lose the edible object. Which?
3. **How new is new enough?** The base keeps the pilot's kinds of event, so the method's machinery
   applies, but changes the layout, the entities and the symmetry structure. Is that far enough
   from the pilot for decision 28, or should the events change too (a risk to the frozen method,
   which the calibration world would catch)?
4. **The overlap sweep's levels.** Which differences between the two worlds: missing objects,
   missing events, an extra place, or a mix?

## The symmetry table (computed 30 November)

`scripts/worlds/symmetry_table.py`, visit-weighted with episode lengths uniform on 20-60. Each switch
breaks only its own symmetry; the other two stay exact (0%) at every weight. The base world's
automorphism group has 8 elements.

| Switch weight | Place mirror: violation (cost) | Agent swap: violation (cost) |
|---|---|---|
| 1 (exact) | 0% | 0% |
| 21/20 | 0.6% (0.0003) | 0.5% (0.0001) |
| 11/10 | 1.2% (0.0012) | 0.9% (0.0004) |
| 5/4 | 2.9% (0.0065) | 2.2% (0.0024) |
| 3/2 | 5.4% (0.0217) | 4.0% (0.0081) |
| 2 | 9.3% (0.0642) | 7.1% (0.0245) |
| 3 | 14.7% (0.1610) | 11.5% (0.0629) |
| 5 | 20.7% (0.3337) | 16.7% (0.1341) |

**Suggested levels** (to confirm before the pre-registration): the near-symmetry ladder at mirror
weights 11/10, 3/2, 3 and 5 (1.2%, 5.4%, 14.7%, 20.7%); the interventions at agent weights 5/4, 2
and 5 (2.2%, 7.1%, 16.7%). For reference, in the pilot-derived lured world the method confused
near-symmetries at 3-5% and rejected those at 25% or more (experiment log, entry 85).

## Renderer checks (done, 30 November)

`tests/render/test_ring_renderer_checks.py`: for each of the ring's three symmetries, rendering a
relabelled episode gives exactly the original sentences with the entities' words exchanged
(language), and exactly the original frames with the entities' colours and patches exchanged (grid
video). Every word stem has the same length. Rendering commutes with any relabelling; what makes
these three symmetries is that the world produces the relabelled history equally often (the
automorphism check), and each pair's random colour key is equally likely under any relabelling.

## The overlap sweep's and calibration worlds (computed 30 November)

`scripts/worlds/structure.py`:

| World | States | Automorphisms | Notes |
|---|---|---|---|
| Calibration (four places in a Y, three objects) | 24,192 | 4 | agent swap x one place swap |
| Ring without the pin | 24,192 | 4 | agent swap x mirror; the object swap goes with its partner |
| Ring without the bead | 24,192 | 4 | the same |
| Ring without feeding | 129,024 | 32 | every rotation and reflection of the ring returns |
| Ring with the cairn (a fifth place off the ford) | 399,000 | 8 | the base world's 8; three times the states |

**Proposed overlap levels**, each a pair of worlds (language stream, observation stream):

1. Identical: (ring, ring).
2. One-sided, a missing object: (ring, ring without the pin). The language describes an object the
   observer never sees.
3. Two-sided, missing objects: (ring without the bead, ring without the pin). Replaced by (ring without
   the pear, ring without the pin), decision 63: the bead and the pin have identical roles, so the
   first pair had the same dynamics on both sides. Each stream has an
   object the other lacks.
4. Two-sided, mixed: (ring without feeding, ring without breaking). The language lacks the "eat at
   the well" events; the observer lacks the "breaks when dropped" events. Chosen over the cairn world
   (30 November), which is three times the size.

The cairn world is three times the base world's size, which makes its grid pairs dearer; a cheaper
alternative for level 4 is a fifth place nobody can enter from the language side's events, or a
different change of layout at four places. To decide when the overlap pipeline is built.

**Pipeline for the overlap sweep:** pair generation now takes a separate observation-stream world
(`obs_world`, `obs_world_args` in the corpus config), recorded in the pair's hidden key (tested).
Scoring on shared facts is built (tested): decoded frames are read in the observation world, and
both they and the truth are projected onto the entities and places the two worlds share (matched by
name); a prediction that puts something in a place the language world lacks counts as wrong. The
report lists the shared facts. Still to build: an alignment that allows an entity no word names on
the observation side (it allows one on the language side; experiment log, entry 66).

## The noise-floor world (settled 30 November)

The world needs every relabelling far from a symmetry (decision 26). Agent and mirror habits of 3
break those cleanly (11.5% and 14.7%), but the objects stay close because breaking and eating are
rare. A new rule tells objects apart: how readily each is taken (`takes`, default all alike, so no
existing world changes). Searched with `scripts/worlds/noise_floor.py` over all 96 relabellings of
objects, with and without the agent swap and the mirror:

| Take weights (jar : pear : bead : pin) | Nearest relabelling |
|---|---|
| 1 : 1 : 3 : 1 | 1.8% (pear with pin) |
| 1 : 2 : 4 : 8 | 3.4% (bead with pin) |
| 1 : 3 : 9 : 27 | 3.9% (bead with pin) |
| 1 : 4 : 16 : 64 | 3.6% (bead with pin) |

Taking is rare, so take weights level off; dropping weights alone (27 : 9 : 3 : 1) gave 3.1%. A
second rule, how readily each object is dropped (`drops`), sets how long each is carried. Together:

| Take weights, drop weights | Nearest relabellings |
|---|---|
| 1 : 3 : 9 : 27, and 27 : 9 : 3 : 1 | **7.8%** (jar with pear), 10.6% (agent swap), 11.8%, 11.9% (mirror) |

**The noise-floor world:** `ring(agent=3, mirror=3, takes=(1, 3, 9, 27), drops=(27, 9, 3, 1))`.
Every relabelling is at least 7.8% from a symmetry, past the pilot's aim of about 6% and clear of
the 3-5% at which the method has confused near-symmetries (entry 85). Both new rules default to
all objects alike, so no other world changes.

## Still to do

2. Finish the overlap pipeline: unmatched entities on the observation side (a method change, so
   before the method is re-frozen).
3. Confirm the ladder and intervention levels, and the overlap levels, for the pre-registration.
