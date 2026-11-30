# Pre-registration: Predicting the Limits of Unsupervised Grounding

**Status: draft skeleton (30 November).** Not yet registered. To be published on OSF before any main
condition runs (technical decision 34), with the code commit it names tagged in the repository.
Places marked [TBD] wait on a decision (listed at the end) or on the re-frozen method.

Design of record: [the proposal](proposal.md). This document fixes what the proposal leaves to be
set in advance: the worlds and their computed symmetries, the conditions and their sample sizes,
the frozen method, and every test, threshold and decision rule.

## 1. Question and hypotheses

A built world produces two independent streams: descriptions in an invented language, and silent
observations of the world (grid video, with state vectors as a comparison format). One model is
trained from scratch on each. The two are aligned with no paired data and scored against the
world's ground truth.

| | Hypothesis | Falsified if |
|---|---|---|
| H1 | The language model encodes world state | State probes do no better than on the grammar-only control, or causal-consequence probes and the continuation test do no better than on the scrambled-world control |
| H2 | The two models can be aligned with no paired data | Accuracy up to symmetry does not exceed the co-occurrence baseline and the scrambled-world control |
| H3 | Remaining errors follow the world's symmetries, and near-symmetries are confused in proportion to how nearly they hold | Model-attributable errors above the noise floor fall outside the predicted symmetries and near-symmetries; or confusion does not rise as violation rate falls; or a confusion persists after its symmetry is broken beyond the registered amount |
| H4 | Alignment degrades gracefully as the two worlds diverge, including when each describes things the other lacks | Accuracy collapses at small divergence, or falls as worlds become richer |

Confirmatory tests are those in section 6; everything else is exploratory and reported as such.

## 2. The worlds

All main conditions use worlds built new for them, not the pilot world or worlds derived from it
(technical decisions 28 and 33). Full design: [world-design.md](world-design.md).

**Base world** (`ring()`): four places on a ring with one feeding place; two interchangeable agents;
four objects (one breaks when dropped, one can be eaten, two have identical roles). The pilot's kinds
of event (go, take, drop, eat, get hungry). 129,024 states.

**Its symmetries, computed before any model is trained** (`sim/symmetry.py`): the automorphism group
has exactly 8 elements, every combination of the agent swap, the place mirror and the object swap.

**Near-symmetries and their scores** (violation rate, visit-weighted, episodes of 20-60 steps; symmetry
cost in brackets). Each switch breaks only its own symmetry; the others stay exact.

| Condition | Switch | Relabelling | Violation rate (cost) |
|---|---|---|---|
| Ladder 1 | mirror 11/10 | place mirror | 1.2% (0.0012) |
| Ladder 2 | mirror 3/2 | place mirror | 5.4% (0.0217) |
| Ladder 3 | mirror 3 | place mirror | 14.7% (0.1610) |
| Ladder 4 | mirror 5 | place mirror | 20.7% (0.3337) |
| Intervention 1 | agent 5/4 | agent swap | 2.2% (0.0024) |
| Intervention 2 | agent 2 | agent swap | 7.1% (0.0245) |
| Intervention 3 | agent 5 | agent swap | 16.7% (0.1341) |

[TBD: confirm these levels (decision D-levels below).]

**Noise-floor world:** `ring(agent=3, mirror=3, takes=(1, 3, 9, 27), drops=(27, 9, 3, 1))`; every
relabelling at least 7.8% from a symmetry.

**Overlap sweep worlds** (language world, observation world): identical; one-sided (observer lacks an
object); two-sided objects (each lacks a different object); two-sided mixed (language lacks the
feeding events, observer has an extra place). [TBD: the cheaper option for level 4.]

**Calibration world** (`calibration()`): a separately built Y-shaped world, used only to check the
frozen method before the main conditions.

**Renderer checks:** every symmetry above survives both renderers (`tests/render/
test_ring_renderer_checks.py`): word forms of one length, random colours per pair.

## 3. Conditions

| Condition | Format | World(s) | Pairs | Tests |
|---|---|---|---|---|
| Exact symmetries | state vectors | base | 100 | H2; H3 exact (swap rate) |
| Near-symmetry ladder | grid | ladder 1-4 | [TBD] per level | H2; H3 graded |
| Interventions | grid | intervention 1-3 | [TBD] per level | H3 interventions |
| Noise floor | grid | noise-floor world | [TBD] | H3 noise floor |
| Overlap sweep | grid | 4 levels | [TBD] per level | H4 |
| Calibration | grid | calibration world | 3-5 | method check only, not a test |
| H1 checks | language models of the base world and of the controls | base, scrambled, grammar-only | [TBD] | H1 |

**Controls** (proposal, Controls): co-occurrence alignment on every condition; lookup-table world
model beside every H2 result; scrambled world; grammar only; symmetry-free world (the noise floor);
cipher of a language stream; identical worlds (overlap level 1). [TBD: which conditions get the
lookup-table control, given its cost.]

## 4. Sample sizes

The unit of analysis is an independent pair: one independently sampled corpus pair, one trained
model pair and its alignment. Restarts within a pair are summarised, never counted.

**Exact symmetries:** 100 pairs. Exact binomial two one-sided tests at α = 0.05 per side, bounds 35% and
65%: 80% power if the true swap rate is 50%; power first reaches 80% at 96 pairs and stays above it
from 100 (`literature/methods/equivalence-power-multiplicity.md`).

**H2:** not a constraint. Between-pair standard deviation of accuracy was about 14 points on state
vectors (3 pilot pairs) and about 2 on grid video (2 fresh pairs). Simulated one-sided permutation
tests against a co-occurrence control near 0.5% have power near 1 from 5 pairs per condition.

**H3 graded (near-symmetry ladder):** the constraint. Counting only each pair's chosen mapping (the
across-pair confusion), a one-sided rank test of confusion against violation rate over 4 levels has
roughly this power, for assumed confusion rates (not measured; scenarios only):

| Assumed confusion rate at the 4 levels | 10 pairs/level | 15 | 20 | 30 |
|---|---|---|---|---|
| strong: 45%, 25%, 5%, 2% | 0.90 | 0.98 | 0.99 | 1.00 |
| moderate: 35%, 20%, 10%, 5% | 0.61 | 0.77 | 0.86 | 0.96 |
| weak: 25%, 18%, 12%, 8% | 0.30 | 0.37 | 0.48 | 0.63 |

The within-pair confusion rate (share of a pair's sentences decoded to the relabelled state) is
measured too and adds power, so these are lower bounds. [TBD: the minimum effect size the design is
powered for, and so the pairs per level (decision D-power).]

## 5. The frozen method

[TBD: after the re-freeze (technical decision 32; unmatched observed entities for the overlap sweep).]
To record: the config file and its hash; the code commit (tagged); the seeds scheme; the tuning pairs
it was developed on (pilot-world grid pairs 1-2; fresh pairs 3-4 used once each to confirm the
previous frozen config); its result on the calibration world. Nothing is tuned after registration.

## 6. Analysis plan (confirmatory)

- **H1.** State probes against the grammar-only control; causal-consequence probes against the
  scrambled-world control. The continuation test (adapted from Vafa et al., 2024) measures how often
  the language model's continuations tell apart world states that differ, and fail to tell apart
  states that are the same, against both controls. [TBD: the test and threshold for each comparison.]
- **H2.** Accuracy up to symmetry on held-out sentences exceeds both the co-occurrence baseline and
  the scrambled-world control: one-sided permutation test across independent pairs, minimum effect
  size [TBD], Holm correction across conditions. The lookup-table control is reported beside each
  result as what the learned world model adds; it is not part of the test.
- **H3, exact symmetries.** Swap rate across pairs tested for equivalence to 50% with two one-sided
  exact binomial tests, bounds 35% and 65% [TBD: the written reason for the bounds], α = 0.05 per side
  [TBD: corrected or not across symmetries, decision D2]; equivalently the 90% Clopper-Pearson
  interval inside the bounds. If neither this test nor a two-sided test of 50% is significant, the
  result is inconclusive. **Within each pair**, partial confusion is checked by the share of held-out
  episodes decoded with one naming of the symmetric entities, judged with episodes as the unit
  [TBD: the threshold and minimum episodes, decision D3].
- **H3, pooled grid swap rate.** Over the grid pairs of every condition where the agent swap is
  exact (ladder, overlap), after a test that the swap rate does not differ between those worlds
  [TBD: the homogeneity test]: the same equivalence test if the pooled count reaches the required
  power, otherwise reported as supporting evidence.
- **H3, near-symmetries.** The rank correlation between violation rate and confusion rate is tested
  against the pre-registered negative direction, with confusion measured within pairs and as the
  share of pairs whose chosen mapping is the relabelled one. The same test for symmetry cost; the two
  predictors compared.
- **H3, overall.** Model-attributable confusions above the noise floor (measured on the noise-floor
  world) are predicted by the computed symmetries and near-symmetries: agreement between predicted
  and observed confusion matrices against a permutation null.
- **H3, interventions.** Above its registered violation rate, each intervention removes its
  predicted confusion and leaves the others unchanged within equivalence bounds [TBD: bounds and the
  registered threshold]. Below it, its confusion is tested as a near-symmetry.
- **H4.** Accuracy on shared facts as a curve against world overlap, with uncertainty across pairs;
  no single threshold. "Collapses at small divergence" is defined as [TBD].
- **Bayesian report** [TBD, decision D4]: HDI within a region of practical equivalence with the same
  bounds, as a secondary description.

## 7. Rules

- **Failed runs.** [TBD: what counts as a failed run (for example a model that doesn't train, or H1
  failing for a pair) and how it is replaced.] If H1 fails overall, phase 4 scales up the model or the
  world rather than stopping (proposal, work plan).
- **Deviations.** Any deviation from this document is reported with its reason, and analyses under
  the registered plan are reported alongside.
- **Exploratory analyses** are labelled as such and not used to support the hypotheses.
- **Reporting.** Full confusion matrices, the objective diagnostic, every control, both observation
  formats and null results.
- **Data and code.** Released with the results: simulator, renderers, corpora seeds, trained models,
  alignment outputs and analysis scripts.

## 8. Decisions still open before registration

1. **The reason for the 35-65% bounds** (the bounds and 100 pairs are decided).
2. **D2:** Holm correction across exact symmetries, or each a separate claim.
3. **D3:** the within-pair threshold and minimum episodes per pair.
4. **D4:** whether to add the Bayesian report.
5. **D-levels:** confirm the ladder, intervention and overlap levels.
6. **D-power:** the minimum effect size for H2 and H3 graded, and so the pairs per condition.
7. **The re-frozen method** (speed-ups; unmatched observed entities), its calibration-world check.
8. **H1's tests and thresholds; H4's definition of collapse; the interventions' equivalence bounds;
   the homogeneity test; the failed-run rules.**
