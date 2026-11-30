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

## Next steps once agreed

Build the base world and its switches in `sim/worlds.py`; compute the symmetry table for every
condition; run the renderer checks; then fit the habit weights to the target violation rates. All on
the CPU, while the GPU runs the speed-up tests.
