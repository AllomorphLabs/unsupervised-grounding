# Pre-registration: Predicting the Limits of Unsupervised Grounding

**Status: final draft (2 December); every decision settled and the method frozen.** Not yet
registered. To be published on OSF before any main condition runs (technical decision 34), with the
code commit it names tagged in the repository. Places marked [TBD] wait only on the last
confirmation and calibration results (section 5).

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

Levels confirmed (30 November). The registered threshold for the interventions is a violation rate of 10%: intervention 1 is below it, 2 and 3 above.

**Noise-floor world:** `ring(agent=3, mirror=3, takes=(1, 3, 9, 27), drops=(27, 9, 3, 1))`; every
relabelling at least 7.8% from a symmetry.

**Overlap sweep worlds** (language world, observation world):

1. Identical: (`ring()`, `ring()`).
2. One-sided: (`ring()`, `ring(drop=("pin",))`); the observer never sees an object the language
   describes.
3. Two-sided, objects: (`ring(drop=("bead",))`, `ring(drop=("pin",))`).
4. Two-sided, mixed: (`ring(feeding=False)`, `ring(breaking=False)`); the language lacks the "eat at
   the well" events, the observer lacks the "breaks when dropped" events. Same size as the base world.

**Calibration world** (`calibration()`): a separately built Y-shaped world, used only to check the
frozen method before the main conditions.

**Renderer checks:** every symmetry above survives both renderers (`tests/render/
test_ring_renderer_checks.py`): word forms of one length, random colours per pair.

## 3. Conditions

| Condition | Format | World(s) | Pairs | Tests |
|---|---|---|---|---|
| Exact symmetries | state vectors | base | 132 | H2; H3 exact (swap rate) |
| Near-symmetry ladder | grid | ladder 1-4 | 20 per level | H2; H3 graded |
| Interventions | grid | intervention 1-3 | 10 per level | H3 interventions |
| Noise floor | grid | noise-floor world | 10 | H3 noise floor |
| Overlap sweep | grid | 4 levels | 10 per level | H4 |
| Calibration | grid | calibration world | 3-5 | method check only, not a test |
| H1 checks | language models of the base world and of the controls | base, scrambled, grammar-only | 10 each | H1 |

**Controls** (proposal, Controls): co-occurrence alignment on every condition; lookup-table world
model beside every H2 result; scrambled world; grammar only; symmetry-free world (the noise floor);
cipher of a language stream; identical worlds (overlap level 1). The lookup-table control runs on 5
pairs of the ladder and 5 of the exact-symmetry condition, enough to report what the learned world
model adds (it is not part of any test).

The scrambled world has the base world's entities and kinds of event, but no consequence depends on
which entity is involved: an agent can move from any place to any other, any dropped object may
break, and a hungry agent can eat anywhere or eat anything it holds, each at a rate shared by all
entities and matched to the base world's on average, drawn afresh at every step (technical decision
38). Every relabelling is then a symmetry of it, so its alignment is scored up to the base world's
symmetry group, the same measure as the condition it is compared with. The grammar-only stream is a
base-world language stream with every word redrawn at random: each agent, object or place by one of
the same kind with that kind's frequencies, and each verb by one that fits the same sentence frame,
so syntax and word frequencies are kept and nothing depends on the world (technical decision 39).
The cipher of a language stream is a second base-world language stream in the same vocabulary,
from independent episodes, with every token substituted at random; the substitution is recovered
by expectation-maximisation against a trigram model counted from a plain stream, with no pairs
(technical decision 27). This departs from the proposal's "the same alignment": a cipher has no
frames to be read against. It is scored by the main result's measure, held-out sentences
deciphered entirely correctly, exactly and up to the base world's symmetries, on 10 pairs.

## 4. Sample sizes

The unit of analysis is an independent pair: one independently sampled corpus pair, one trained
model pair and its alignment. Restarts within a pair are summarised, never counted.

**Exact symmetries:** 132 pairs. The base world has three exact symmetries, each tested for a 50% swap
rate on the same pairs, with Holm correction across the three. Exact binomial two one-sided tests,
bounds 35% and 65%: at the strictest Holm level (α = 0.05/3 per side) power stays at or above 80% from
132 pairs if the true rate is 50% (uncorrected, 100 pairs would suffice;
`literature/methods/equivalence-power-multiplicity.md`).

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
measured too and adds power, so these are lower bounds. **The design is powered for the moderate
scenario: 20 pairs per ladder level (power 0.86 on the across-pair measure alone).** Every other grid
condition has 10 pairs.

## 5. The frozen method

The alignment method was developed only on worlds derived from the pilot world (technical
decision 28) and is fixed here. Nothing is tuned after registration.

**Code:** commit [TBD], tagged `prereg-v1` in the repository.

**Grid video:** `configs/grid-frozen-v2.yaml` (sha256
`fc3d34037b8a36784dfc519d85414ec2f43d35e5cff6f80b42978e6441355217`). In outline, for each pair:

1. The language model's sentence summaries and the frame model are trained from scratch, each on
   its own stream: the language model for a fixed 50,000 steps (`configs/lang-50k-steps.yaml`),
   the frame model for a fixed 20,000 (`configs/grid-frame-model.yaml`; technical decision 36).
2. The frame stream's structure (its things, places and their appearances) is read from the frame
   stream alone, and frames are redrawn from their facts (decision 29).
3. Candidate readings (which word names which thing and place) are ranked by raw word counts,
   including readings in which one word names nothing seen or one thing has no word (decision 35,
   for the overlap sweep). The 24 best are screened with a short fit; 6 go forward.
4. Each finalist is fitted by expectation-maximisation with a particle filter, in four variants
   (decision 32), with split moves for facts the language barely marks. The two finalists with the
   highest selection scores are fitted again from a second seed (decision 37).
5. The reading with the highest selection score (the fit's own likelihood on held-out language
   episodes) is the pair's mapping. It is scored against the truth only afterwards.

Two faster variants of the filter (the frame model's sampler with its units sorted by degree;
episodes batched by length) were tested and left out (experiment log, entry 117).

**State vectors:** `configs/stats-frozen-v2.yaml` (sha256
`4a4debc1b92e7d3a6b8957869c7b7bbd08ca4614616d88c34b3a511a451ea99c`): the method confirmed on two fresh
pairs in entry 87, with the same deterministic counting and second seed.

**Seeds:** pair *k* uses root seed *k* for its corpora; every model and alignment seed is derived
from the root seed by a fixed scheme (`runs/seeds.py`; training seeds in `models/train.py`), and
every run records its config, seeds and commit (`runs/record.py`). Word counts are added in a fixed order on the GPU, so a run reproduces exactly from them.

**Development history:** tuned on pilot-world grid pairs 1 and 2 and state-vector pairs 0-2 and
lured pair 0; fresh grid pairs 3 and 4 and lured pairs 1 and 2 were each used once to confirm an
earlier frozen version (experiment log, entries 87, 112-114). The re-frozen version was confirmed,
with pass rules fixed before the runs (entry 117), on:

- an overlap test pair (the observer's world lacks the stone): it selected the true reading, matched
  every observed thing and place correctly and left the stone's word unmatched, decoding 62.4% of
  held-out sentences exactly on the facts both worlds share;
- tuning pair 1: it selected the true reading, decoding 61.0% of held-out sentences exactly (chance
  0.03%). Every fact was read correctly 95-99% of the time except one agent's hunger (72%): a fit
  can lose one fact while scoring as well as a fit that keeps it, which the selection score can't
  detect. Accuracy was reported, not gated;
- lured pair 0, for state vectors: it selected the true reading, with the agents' words swapped (an
  exact symmetry), decoding 65.8% of held-out sentences up to symmetry (chance 0.04%); the true
  reading as numbered came second, 0.17 behind.

**Calibration world:** the frozen grid method runs once on calibration pairs 0-2, fixed in advance
to pass if it selects the true reading (up to symmetry) on at least 2 of the 3 pairs; a failure
blocks registration until its cause is understood. The calibration world is used for nothing else.
Result: [TBD].

## 6. Analysis plan (confirmatory)

- **H1.** State probes against the grammar-only control; causal-consequence probes against the
  scrambled-world control. The continuation test (adapted from Vafa et al., 2024) measures how often
  the language model's continuations tell apart world states that differ, and fail to tell apart
  states that are the same, against both controls. For each fact, probe accuracy for the base world's
  language model is compared with the grammar-only model's by a one-sided permutation test across
  pairs, with a minimum difference of 10 points; the continuation test's rate must exceed the
  scrambled-world control's by at least 10 points, tested the same way. How each is computed
  (technical decision 40):
  - *Points.* Each pair's language model, trained by the frozen config, read at its last layer at
    every sentence end. Every layer is reported; only the last is tested. Probes are fitted on up to
    20,000 sentence ends from training episodes and scored on up to 10,000 from held-out episodes.
  - *State probes.* One linear probe (multinomial logistic regression, fixed small L2 penalty) per
    fact of the state after the sentence's step: each agent's place and hunger, each object's
    location; 8 facts in the base world. Holm correction across the 8; the criterion holds if every
    fact passes. Two-layer probes are reported beside them, untested.
  - *Continuation test.* Pairs of held-out prefixes ending at step boundaries: same-state pairs
    (different histories, one true state) and different-state pairs (one fact differs, and the base
    world's next-event distributions differ), 1,000 of each per model, chosen by the base world's
    dynamics in every condition. Each prefix's next-sentence distribution is the model's
    probability of every sentence that could come next from either state, renormalised over that
    set; a pair is told apart if the two distributions' total variation is at least 0.1. The rate
    is the mean of compression (same-state pairs not told apart) and distinction (different-state
    pairs told apart).
  - *Causal consequences,* measured by the model's own predictions rather than a fitted probe: after
    each sentence whose step has an unsaid consequence (a drop: whether a "breaks" sentence
    follows), the share of cases in which the model's prediction matches what followed: it
    predicts the break when it gives the sentence saying the object breaks a probability above one
    half; up to 2,000 held-out drops per model. This departs from the proposal's "causal-consequence probes",
    because a probe fitted on true labels can learn the rule itself (in the base world only one
    object breaks, so the dropped object's word alone predicts it), and would then measure the
    world rather than the model.
  - *Interventions* on hidden activations along a state probe's direction (Li et al., 2023) are
    exploratory and reported, not tested.
- **H2.** Accuracy up to symmetry on held-out sentences exceeds both the co-occurrence baseline and
  the scrambled-world control: one-sided permutation test across independent pairs, minimum effect
  size 20 points of accuracy above the stronger of the two controls, Holm correction across
  conditions. The lookup-table control is reported beside each
  result as what the learned world model adds; it is not part of the test.
- **Exploratory, beside H2: a zero-pair geometric baseline.** The two models are also aligned by
  distribution matching alone, the Wasserstein Procrustes alignment of Schnaus et al. (2026) with no
  pairs: the language model's sentence summaries against the frame model's embeddings of the frames
  of the observation stream. Each held-out sentence is decoded to the state of the frame its mapped
  summary lands nearest, and scored exactly as the method is (accuracy up to symmetry). Its settings
  were fixed on the pilot-world tuning pairs (`configs/zero-pair-frozen.yaml`, sha256
  `9bc9a5078557ab4ed15b45451de4c038115408c277cae6ac812045240db1b5fe`; `grounding.align.procrustes`,
  with three departures from GeoWarP found necessary on synthetic data, experiment log entry 118).
  On both tuning pairs it decodes 0.01-0.03% of held-out sentences up to symmetry, chance level,
  in each of three forms tried (64 or 16 dimensions; language points pooled over 30 positions or
  not). It runs on every pair
  on which H2 is tested. It is reported beside each H2 result and is not used to support any
  hypothesis. Why: Balestriero & LeCun (2026b) report that with no pairs, distribution matching
  "barely aligns" real modalities, and the pilot found the same for representation matching
  (proposal, *The pilot changed the method*); this measures it in the project's worlds.
- **H3, exact symmetries.** Swap rate across pairs tested for equivalence to 50% with two one-sided
  exact binomial tests, bounds 35% and 65%, α = 0.05 per side with Holm correction across the
  base world's three exact symmetries; equivalently the Clopper-Pearson interval of matching level
  inside the bounds. **Why these bounds:** a swap rate outside 35-65% means one naming is chosen
  nearly twice as often as the other (65:35), which would show that the data or the method
  systematically favours one assignment; within them, a preference that small is treated as no
  preference. The width is also what 132 pairs can resolve at 80% power, and is stated as such. If neither this test nor a two-sided test of 50% is significant, the
  result is inconclusive. **Within each pair**, partial confusion is checked by the share of held-out
  episodes decoded with one naming of the symmetric entities, with episodes as the unit: each
  held-out episode takes the naming that decodes more of its sentences correctly, and a pair passes
  if at least 95% of its 300 scored episodes take the same naming.
- **H3, pooled grid swap rate.** Over the grid pairs of every condition where the agent swap is
  exact (ladder, overlap), after an exact Fisher-Freeman-Halton test that the swap counts don't
  differ between those worlds (α = 0.05; pooled only if it doesn't reject): the same equivalence test if the pooled count reaches the required
  power, otherwise reported as supporting evidence.
- **H3, near-symmetries.** The rank correlation between violation rate and confusion rate is tested
  against the pre-registered negative direction, with confusion measured within pairs and as the
  share of pairs whose chosen mapping is the relabelled one. The same test for symmetry cost; the two
  predictors compared.
- **H3, overall.** Model-attributable confusions above the noise floor (measured on the noise-floor
  world) are predicted by the computed symmetries and near-symmetries: agreement between predicted
  and observed confusion matrices against a permutation null.
- **H3, interventions.** Above its registered violation rate, each intervention removes its
  predicted confusion and leaves the others unchanged. The registered threshold is a violation rate of
  10%. Above it, the agent swap rate must fall below 10% (one-sided exact binomial test), and the
  mirror and object confusion rates must stay within ±15 points of the base world's (two one-sided
  tests). Below it, its confusion is tested as a near-symmetry.
- **H4.** Accuracy on shared facts as a curve against world overlap, with uncertainty across pairs;
  no single threshold. "Collapses at small divergence" means accuracy on shared facts at overlap
  level 2 below half the identical-world accuracy (one-sided permutation test across pairs).
- **No Bayesian report.** Once error rates are matched it has nearly the same power as the two
  one-sided tests (literature/methods/equivalence-within-pair-bayesian.md), so it would add length,
  not evidence.

## 7. Rules

- **Failed runs.** A run fails only if training breaks down: non-finite values, or a model whose
  validation loss never beats a unigram baseline. A failed pair is replaced by one with a fresh seed,
  at most 20% of a condition's pairs, and every replacement is reported. No pair is excluded for a
  poor alignment or for failing H1. If H1 fails overall, phase 4 scales up the model or the
  world rather than stopping (proposal, work plan).
- **Deviations.** Any deviation from this document is reported with its reason, and analyses under
  the registered plan are reported alongside.
- **Exploratory analyses** are labelled as such and not used to support the hypotheses.
- **Reporting.** Full confusion matrices, the objective diagnostic, every control, both observation
  formats and null results.
- **Data and code.** Released with the results: simulator, renderers, corpora seeds, trained models,
  alignment outputs and analysis scripts.

## 8. How this document was settled

- **Design decisions** (30 November): the bounds' reason, Holm across exact symmetries (132 pairs),
  the within-pair threshold, no Bayesian report, the levels, power for a moderate graded effect,
  H2's minimum effect, H1's tests, H4's collapse, the interventions' threshold and bounds, the
  homogeneity test, the failed-run rules and the lookup-table control's coverage.
- **The method, re-frozen** (1 December): exact speed-ups and fixed-order word counts (technical
  decision 32), spare words for the overlap sweep (35), a fixed-length language model (36) and a
  second seed for the two leading finalists (37). Confirmed with pass rules fixed in advance, and
  checked on the calibration world (section 5).
- **The controls and H1's measures** (1-2 December): the scrambled world (technical decision 38),
  grammar only (39), the cipher against a trigram model (27), how H1 is computed (40), and the
  zero-pair baseline's settings, fixed on the tuning pairs.

Nothing remains to be decided. Between this draft and registration, only the results marked [TBD]
in section 5 are filled in.
