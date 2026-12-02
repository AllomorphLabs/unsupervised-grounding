# Predicting the Limits of Unsupervised Grounding: Pre-registration

**Shane Armstrong**, Allomorph Labs

Pre-registration · Version 1 (final draft) · 2 December 2026

*To be registered on the Open Science Framework before any main condition runs, with the code
commit it names tagged `prereg-v1` in the project repository. The study's rationale and design are
set out in the accompanying [research proposal](proposal.md). Items marked [TBD] await only the
results of the calibration check (Section 6.4) and the final commit.*

## 1. Study information

### 1.1 Description

A simulated world produces two independent data streams: descriptions in an invented language, and
silent observations rendered as grid video (with structured state vectors as a comparison format).
A next-token language model is trained on the first and a next-frame world model on the second, each
from scratch and from independently generated episodes. The two are aligned with no paired data by
decipherment, and every resulting mapping is scored against the simulator's ground truth.

Unpaired alignment can identify meaning only up to the world's automorphisms, the relabellings of
entities that leave the dynamics unchanged. Because the world is built, its automorphisms and
near-automorphisms are computed before any model is trained. This study tests whether alignment
errors follow them exactly, whether near-symmetries are confused in proportion to how nearly they
hold, whether breaking a symmetry removes only its own confusion, and how alignment degrades when
the two streams describe partly different worlds.

### 1.2 Hypotheses

**H1. The language model encodes world state.** *Prediction:* each fact of the world state is read
from the language model more accurately than from a model of the grammar-only control, and the
model's predictions of causal consequences and its continuations distinguish world states better
than those of a model of the scrambled-world control. *Falsified if* state probes do no better than
on the grammar-only control, or the consequence measure and the continuation test do no better than
on the scrambled-world control. The two scrambled-world measures are two views of one property,
knowledge of the world's dynamics, so H1 is falsified if the state probes fail, or if both of them
fail; each is reported separately.

**H2. The two models can be aligned with no paired data.** *Prediction:* accuracy up to symmetry on
held-out sentences exceeds both the co-occurrence baseline and the scrambled-world control by at
least 20 points. *Falsified if* it does not.

**H3. Residual errors follow the world's symmetries, and near-symmetries are confused in proportion
to how nearly they hold.** *Predictions:* (a) each exact symmetry is resolved either way with equal
probability across independent pairs and is not partly confused within a pair; (b) confusion of a
near-symmetry rises as its violation rate falls; (c) breaking a symmetry beyond a registered
violation rate removes its confusion and leaves the others unchanged; (d) above the noise floor,
confusions are predicted by the computed symmetries and near-symmetries. *Falsified if*
model-attributable errors above the noise floor fall outside the predicted symmetries and
near-symmetries; or confusion does not rise as violation rate falls; or a confusion persists after
its symmetry is broken beyond the registered amount. "In proportion" is tested as a monotone
relationship (a rank correlation); no functional form is registered. Section 5.3 sets out which
outcomes support, contradict or leave each part unresolved.

**H4. Alignment degrades gracefully as the described and observed worlds diverge, including when
each describes things the other lacks.** *Prediction:* accuracy on the facts both worlds share
declines gradually across the overlap levels. *Falsified if* accuracy collapses at small divergence,
or falls as worlds become richer.

H3 is the main hypothesis and H2 its precondition. The tests in Section 5 are confirmatory;
everything else is exploratory and reported as such.

## 2. Design plan

### 2.1 Study type

A computational experiment on simulated data. The unit of analysis is an **independent pair**: one
independently sampled corpus pair (language and observation streams), one trained model pair and
its alignment. Restarts within a pair are summarised and never counted as independent observations.

### 2.2 Blinding

The ground truth of every pair (the vocabulary's meanings, the observation stream's drawing key and
every episode's true states) is written to a separate hidden directory. The training and alignment
code never reads it, which is enforced by automated tests. The scoring code refuses to analyse any
main condition until a lock file records the commit at which this pre-registration was published.
Alignment selects its reading with no access to the truth; scoring happens only afterwards.

### 2.3 Worlds

All main conditions use worlds built for this study, sharing nothing with the pilot world on which
the method was developed.

**Dynamics.** At each step one agent, chosen uniformly at random, acts. It moves to a neighbouring
place, takes an object at its place if its hands are empty, drops what it holds, eats if hungry (at
a feeding place, or an edible object it holds), or waits, choosing uniformly among its legal actions
weighted by any habits it has. A fragile object breaks when dropped and an eaten object is used up.
An agent that acts without eating and is not hungry becomes hungry with probability 1/5. All
probabilities are exact rationals.

**Base world.** Four places on a ring (the well, the meadow, the ford and the tower), with feeding at
the well; two agents with identical rules; four objects: a jar (breaks when dropped), a pear
(edible), and a bead and a pin with identical roles. It has 129,024 reachable states.

**Automorphisms.** A relabelling $\sigma$ of agents, objects and places is an automorphism if

$$P(\sigma e, \sigma s' \mid \sigma s) = P(e, s' \mid s)$$

for every state $s$, event $e$ and next state $s'$. Computed exhaustively,
the base world's automorphism group has exactly 8 elements: every combination of the agent swap
(A ↔ B), the place mirror through the well and the ford (meadow ↔ tower) and the object swap
(bead ↔ pin).

**Near-symmetries.** For a relabelling $\sigma$, with states weighted by $w(s)$, the expected share
of time in $s$ under episodes of uniformly random length from 20 to 60 steps:

- the violation rate, the primary score:
  $v(\sigma) = \sum_s w(s)\, \mathrm{TV}\big(P(\cdot \mid s),\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$;
- the symmetry cost, in nats, the secondary score:
  $c(\sigma) = \sum_s w(s)\, \mathrm{KL}\big(P(\cdot \mid s) \,\|\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$.

Each symmetry is broken by one switch, leaving the other two exact ($v = 0$):

| World | Switch | Relabelling broken | Violation rate | Symmetry cost |
|---|---|---|---|---|
| Ladder 1 | both agents prefer the meadow, weight 11/10 | place mirror | 1.2% | 0.0012 |
| Ladder 2 | weight 3/2 | place mirror | 5.4% | 0.0217 |
| Ladder 3 | weight 3 | place mirror | 14.7% | 0.1610 |
| Ladder 4 | weight 5 | place mirror | 20.7% | 0.3337 |
| Intervention 1 | agent A prefers the ford, weight 5/4 | agent swap | 2.2% | 0.0024 |
| Intervention 2 | weight 2 | agent swap | 7.1% | 0.0245 |
| Intervention 3 | weight 5 | agent swap | 16.7% | 0.1341 |

The registered threshold for the interventions is a violation rate of 10%: interventions 1 (2.2%)
and 2 (7.1%) lie below it, intervention 3 (16.7%) above it. Why 10%: in a pilot-derived world the
method confused near-symmetries with violation rates of 3-5% and resolved those of 25% or more, so
10% lies between the two.

**Noise-floor world.** The base world with agent A preferring the ford (weight 3), both agents
preferring the meadow (weight 3), and object-specific rates of being taken (1, 3, 9, 27) and dropped
(27, 9, 3, 1) for the jar, pear, bead and pin. Every relabelling is at least 7.8% from being a
symmetry.

**Overlap levels** (language world, observation world):

1. Identical: base, base.
2. One-sided: base, base without the pin (the observer never sees an object the language describes).
3. Two-sided, objects: base without the bead, base without the pin.
4. Two-sided, events: base without feeding at the well, base in which the jar does not break (the
   language lacks "eats at the well", the observer lacks "breaks").

**Controls.**

- *Scrambled world:* the base world's entities and kinds of event, with no consequence depending on
  which entity is involved. An agent can move from any place to any other, with total weight equal
  to the base map's mean number of neighbours; any dropped object breaks with probability equal to
  the base world's share of fragile objects (1/4); a hungry agent can eat at any place, weighted by
  the share of feeding places, and eat any object it holds, weighted by the share of edible objects.
  Consequences are drawn afresh at every step. Every relabelling is a symmetry of this world, so its
  alignment is scored up to the **base world's** group.
- *Grammar only:* a base-world language stream in which every stem is redrawn independently: each
  agent, object or place by one of the same kind, with that kind's frequencies in the stream; each
  verb by one seen in the same sentence frame, with its frequency there. Suffixes, sentence lengths,
  sentence order and episode boundaries are unchanged. The hidden labels remain those of the
  episodes it was rendered from.
- *Cipher of a language stream:* a second base-world language stream in the same vocabulary, from
  independent episodes, with every token replaced through a random one-to-one substitution.
- *Co-occurrence alignment:* the frozen method with the world model replaced by counted transitions
  of the observation stream and the language model removed, so raw words are matched against raw
  frame statistics, with no trained model (`configs/grid-frozen-v2-cooccurrence.yaml`,
  `configs/stats-frozen-v2-cooccurrence.yaml`). With no sentence summaries, the split moves do not
  run.
- *Lookup-table world model:* the frozen method with the world model replaced by counted transitions
  of the observation stream, the language model kept (`configs/grid-frozen-v2-lookup.yaml`,
  `configs/stats-frozen-v2-lookup.yaml`).
- *Symmetry-free world:* the noise-floor world. *Identical worlds:* overlap level 1.

**Richness ladder** (for H4's richness clause). Three identical-world conditions that differ only in
the world's size, each keeping all three exact symmetries (8 automorphisms, computed):

| Level | World | Reachable states |
|---|---|---|
| Smaller | the base world without the pear | 20,480 |
| Base | the base world (overlap level 1) | 129,024 |
| Richer | the base world with a fifth place, the cairn, reached only from the ford (on the mirror's axis) | 399,000 |

**Calibration world.** Four places in a Y (the square at the centre, joined to the orchard, the quay
and the forge), feeding at the orchard; three objects (a lamp that breaks, an edible plum, a key);
two interchangeable agents. Its automorphisms are the agent swap and the quay-forge mirror. It is
used only to check the frozen method (Section 6.4).

**Renderer checks.** Every symmetry above has been verified to survive both renderers: all word
stems have the same length, and grid colours and patches are assigned at random per pair, so that
rendering commutes with every relabelling. Stems are drawn afresh for every pair, so any effect of the
English-distance filter on one entity's word rather than another's is itself random across pairs.

### 2.4 Conditions

| Condition | Observation format | World(s) | Pairs | Tests |
|---|---|---|---|---|
| Exact symmetries | state vectors | base | 132 | H2; H3 (a) |
| Near-symmetry ladder | grid video | ladder 1-4 | 20 per level | H2; H3 (b) |
| Interventions | grid video | intervention 1-3 | 10 per level | H3 (c) |
| Noise floor | grid video | noise-floor world | 10 | H3 (d) |
| Overlap sweep | grid video | levels 1-4 | 10 per level | H4 |
| Richness ladder | grid video | smaller, richer (base: overlap level 1) | 10 per level | H4 |
| H1 checks | language models | base, scrambled, grammar-only | 10 each | H1 |
| Scrambled-world control | grid video | scrambled world | 10 | H2 control |
| Cipher | language only | base | 10 | reference for H3 |
| Calibration | grid video | calibration world | 3 | method check (not a test) |

The co-occurrence control runs on every pair of every condition. The scrambled-world control's
alignment runs on 10 grid-video pairs. The lookup-table control runs on the first 10 pairs of ladder
level 1 (grid video), for the secondary test of Section 5.2. In total: 325 trained model pairs (132
state-vector, 193 grid-video), 10 grammar-only language models and 10 cipher pairs (language only).
The H1 checks reuse the language models of overlap level 1 (base) and of the scrambled-world control.

### 2.5 Randomisation

Pair *k* of condition *c* uses a root seed derived from the condition's name and *k* (the first 32
bits of the SHA-256 hash of "*c*:*k*"), so no two conditions share a seed and pairs are independent
across conditions as well as within them. The language and observation streams, the vocabulary, the
token numbering, the observation key, the held-out split, model training and alignment each draw from
independent seeds derived from the root by a fixed scheme, so the two streams of a pair are
statistically independent and every pair regenerates exactly from its root seed.

## 3. Sampling plan

### 3.1 Existing data

**Registration prior to creation of data** for the main conditions: at the time of registration, no
corpus, model or alignment has been generated in any main world, apart from renderer checks run on
small test corpora that were not trained or aligned. The method was developed on the pilot world and
worlds derived from it (Section 6.3), which share no world with the main conditions.

### 3.2 Data collection procedures

For each pair:

1. **Corpora.** Each stream has 50,000 episodes, generated independently, with lengths drawn
   uniformly from 20 to 60 steps; 10% of each stream's episodes are held out. Every episode starts
   from a uniformly random state with all objects intact and no agent hungry.
2. **Language.** Each episode opens with sentences stating where every agent and object starts, in
   random order. Each step is then rendered as a sentence for the event, followed by a sentence for
   each change it causes (an object breaking, an agent becoming hungry); with probability 0.1 per
   step a past-tense sentence repeats an earlier event of the episode. The language is
   subject-object-verb with case and tense endings, tokenised into stems and endings. Every stem is
   generated at random per pair and kept only if it is at least three edits from the English words
   for its meaning and at least two from each of the 20,000 most common English words.
3. **Observations.** Grid video: each place a patch of 2 × 3 cells; each agent and object drawn as one
   cell in a channel of its own appearance (an agent normal or hungry, a fragile object intact or
   broken), in a random free cell of its place, a carried object in its carrier's cell; channels and
   patch order shuffled per pair; nothing marks which agent acted. State vectors: every fact as a
   yes/no value, in a per-pair shuffled order, with the acting agent marked.
4. **Training.** The language model (6 layers, width 256, with a 64-dimensional sentence summary
   trained to predict the next 48 tokens) trains for exactly 50,000 steps. The world model (4
   layers, width 128, predicting each frame value in turn) trains for exactly 20,000 steps. No
   pretrained weights or tokenisers are used.
5. **Alignment and scoring.** The frozen method of Section 6, then scoring against the hidden truth
   of 300 held-out language episodes per pair, drawn from the pair's held-out episodes with the pair's
   alignment seed before any scoring.

### 3.3 Sample size and rationale

**Exact symmetries (132 pairs, state vectors).** The base world's three exact symmetries are each
tested for a swap rate of 50% on the same pairs, with Holm correction across the three. With exact
binomial two one-sided tests and bounds of 35% and 65%, power is at least 80% from 132 pairs at the
strictest Holm level ($\alpha = 0.05/3$ per side) if the true rate is 50%; 132 is chosen from the exact power
function at a value from which power stays above the target. Without correction 100 pairs would
suffice.

**H2.** Not limiting. Between-pair standard deviations of accuracy were 13.8 points on state vectors
(3 pilot pairs) and about 2 points on grid video (2 fresh pairs, too few to rely on). Simulated
one-sided permutation tests against a co-occurrence control near 0.5% have power near 1 from 5 pairs.

**H3 graded (20 pairs per ladder level).** Counting only each pair's chosen mapping, a one-sided
rank test of confusion against violation rate over the four levels has approximately the following
power, for assumed confusion rates (scenarios, not measurements):

| Assumed confusion at the 4 levels | 10 pairs per level | 15 | 20 | 30 |
|---|---|---|---|---|
| Strong: 45%, 25%, 5%, 2% | 0.90 | 0.98 | 0.99 | 1.00 |
| Moderate: 35%, 20%, 10%, 5% | 0.61 | 0.77 | 0.86 | 0.96 |
| Weak: 25%, 18%, 12%, 8% | 0.30 | 0.37 | 0.48 | 0.63 |

The design is powered for the moderate scenario (0.86 on the across-pair measure alone). The
within-pair measure is reported beside it; with one reading selected per pair it carries little
extra information, so no power is claimed for it.

**Other conditions (10 pairs each).** Power analyses were run only for H2 and H3 (a) and (b). Every
other condition has 10 pairs, the floor the proposal sets per condition; each of their tests below is
chosen to be able to reach significance at that size, and its smallest attainable p-value is stated.

### 3.4 Stopping rule

Sample sizes are fixed in advance. Every registered pair is run and reported; no condition is
stopped early or extended on the basis of its results.

## 4. Variables

### 4.1 Manipulated variables

- **World:** base; ladder level (mirror weight 11/10, 3/2, 3, 5); intervention level (agent weight
  5/4, 2, 5); noise-floor world; overlap level (1-4); calibration world.
- **Observation format:** state vectors (exact-symmetry condition) or grid video (all others).
- **Model:** the trained models, or their replacement in the co-occurrence and lookup-table
  controls; the base language stream, or the grammar-only or scrambled-world stream (H1).

### 4.2 Measured variables

- **Decoded state** of each held-out sentence (from the selected reading's fit).
- **Selected reading:** which word names which entity.
- **Selection scores** of every finalist reading, and of the true reading fitted by the identical
  procedure (the objective diagnostic).
- **Language-model measures (H1):** hidden states at sentence ends; next-sentence probabilities.

### 4.3 Indices

- **Accuracy:** the share of held-out sentences decoded to exactly the true state, with every fact
  correct. **Up to symmetry:** a sentence counts as correct if the decoded state equals any image of
  the true state under the world's automorphism group (the base group for the scrambled world). For
  the overlap sweep, computed on the facts both worlds share.
- **Swap:** for an exact symmetry, whether a pair's selected reading is the true reading composed with
  that symmetry, read from the reading itself (which word names which entity), so there are no ties.
  Only pairs whose selected reading is an image of the true reading under the automorphism group are
  counted; any other reading is a wrong reading, counted under H3 (d). **Swap rate:** the share of the
  counted pairs swapped.
- **Within-pair confusion:** the share of a pair's held-out sentences decoded to the relabelled state
  rather than the true one; for exact symmetries, each held-out episode takes the naming that decodes
  more of its sentences correctly.
- **Across-pair confusion** of a near-symmetry: the share of pairs whose selected reading is the
  relabelled one.
- **Noise floor:** defined in Section 5.3 (d).
- **State-probe accuracy (H1):** per fact, held-out accuracy of a linear probe at the language model's
  last layer.
- **Consequence accuracy (H1):** after each held-out drop, whether the model's probability that the
  next sentence says the dropped object breaks is above one half exactly when it broke.
- **Continuation rate (H1):** the mean of compression and distinction (Section 5.1).
- **Mean per-fact accuracy:** the share of facts decoded correctly, averaged over held-out sentences
  and facts, up to symmetry. Used to compare worlds with different numbers of facts, where
  exact-sentence accuracy falls with the number of facts by construction.
- **Selection margin:** the difference in selection score between the selected reading and the best
  finalist that is not one of its images under the world's symmetries.

## 5. Analysis plan

All tests are at $\alpha = 0.05$, one-sided where a direction is registered.

### 5.1 H1

**Points.** Each pair's language model, read at its last layer at every sentence end. Linear probes
are fitted on up to 20,000 sentence ends from training episodes and scored on up to 10,000 from
held-out episodes. Every layer is reported; only the last is tested, so no layer is chosen by its
result.

**State probes.** One linear probe (multinomial logistic regression with an L2 penalty of
$10^{-4}$ on standardised inputs, fitted by L-BFGS for up to 200 iterations) per fact of the state after the sentence's step: each agent's place and
hunger, and each object's location (at a place, carried by an agent, broken at a place, or gone); 8
facts in the base world. For each fact, the base world's accuracy is compared with the grammar-only
control's by a one-sided permutation test across pairs with a minimum difference of 10 points. The
criterion holds only if every fact passes: an intersection-union test, so each fact is tested at
$\alpha = 0.05$ without correction. Two-layer probes are
reported beside them, untested.

**Causal consequences.** Measured from the model's own predictions, not a fitted probe, because a
probe fitted on true labels could learn the rule itself (in the base world only the jar breaks, so
the dropped object's word alone predicts the break) and so measure the world rather than the model.
After each held-out sentence reporting a drop, the model predicts the break if its probability that
the next sentence says the object breaks exceeds one half (when an object breaks, that sentence
comes immediately after the drop, before any sentence about hunger); accuracy over up to 2,000 held-out drops
per model is compared with the scrambled-world control's by a one-sided permutation test, minimum
difference 10 points.

**Continuation test** (adapted from Vafa et al., 2024, scored as rates). Prefixes of held-out
episodes ending where a step ends, so that the next sentence reports the next event. Pairs are drawn
in two kinds, 1,000 of each per model: *same-state* pairs (different histories, one true state) and
*different-state* pairs (states differing in exactly one fact whose next-event distributions differ
in the base world by a total variation of at least 0.1, so that a perfect model of the base world
would tell them apart). Pairs are chosen by the base world's dynamics in every condition. For each
prefix, the model's probability of every sentence that could come next from either state is
computed by teacher forcing and renormalised over that set; a pair is *told apart* if the two
distributions' total variation is at least 0.1. Compression is the share of same-state pairs not
told apart, distinction the share of different-state pairs told apart, and the continuation rate is
their mean. It is compared with the scrambled-world control's by a one-sided permutation test,
minimum difference 10 points.

**Reference values.** Beside each measure, the value a model that knew its own world's dynamics
exactly would reach is reported: for consequences, 100% in the base world and 75% in the scrambled
world (where any dropped object breaks with probability 1/4), against 75% in both for a model that
knows nothing about which objects break. The base-scrambled difference therefore measures knowledge
of the rule, not how predictable either world is.

**Why these numbers.** The 10-point minimum difference is the smallest gap treated as meaningful for
a measure scored out of 100, fixed before any H1 measure was computed on a main-world model. The
sample counts set the sampling error of each rate: with 10,000 scored sentence ends a probe's
accuracy has a standard error of at most 0.5 points, with 2,000 drops the consequence accuracy below 1.2
points, and with 1,000 pairs of each kind compression and distinction below 1.6 points, each well
inside the 10-point margin. The 0.1 threshold on total variation is a round value fixed in advance,
not tuned on any model: two next-sentence distributions that differ by less than a tenth of their
mass are treated as the same.

### 5.2 H2

Accuracy up to symmetry on held-out sentences is compared with each control separately, and H2
holds in a condition only if both comparisons pass. Against the co-occurrence control, run on the
same pairs, by a one-sided paired permutation test (sign flips of the per-pair differences after
subtracting the 20-point margin). Against the scrambled-world control (10 grid-video pairs), by a
one-sided two-sample permutation test of the difference in means less 20 points; this comparison is
made only in grid-video conditions, so the state-vector condition is compared with the co-occurrence
control alone. The Holm family is the five conditions in which H2 is tested: the exact-symmetry
condition and the four ladder levels. Why 20 points:
on every pair where both have been run, the method beat the co-occurrence control by 43 to 80 points; 20
points is under half the smallest of those gaps, so a method that worked as it has would pass, and a
small, practically meaningless advantage would not.

**Secondary: what the learned world model adds.** On the 10 ladder-level-1 pairs with the
lookup-table control, accuracy with the learned world model is compared with accuracy with the
lookup table by a one-sided paired permutation test (no margin; smallest attainable p-value
1/1024). It is reported beside H2 and does not decide it. The language model has no comparable
count-based replacement in this study; that is a stated limitation.

### 5.3 H3

**(a) Exact symmetries.** For each of the base world's three exact symmetries, the swap rate across
the 132 state-vector pairs is tested for equivalence to 50% by two one-sided exact binomial tests
with bounds of 35% and 65%, $\alpha = 0.05$ per side, Holm-corrected across the three symmetries
(equivalently, the Clopper-Pearson interval at the matching level lies inside the bounds). A swap
rate outside 35-65% means one naming is chosen nearly twice as often as the other, which would show
that the data or the method systematically favours one assignment; a preference smaller than that
is treated as none. The width is also what 132 pairs can resolve at 80% power, and is stated as such.
If neither the equivalence test nor a two-sided test of 50% is significant, the result is
inconclusive; a significant two-sided test with the equivalence test failing contradicts (a).
**Within each pair**, partial confusion is checked with episodes as the unit: a pair passes if at
least 95% of its 300 scored episodes take the same naming of the symmetric entities, and the
within-pair prediction holds if at least 90% of the counted pairs pass.

**What (a) can and cannot show.** The vocabulary, the token numbering and the observation key are
drawn afresh for every pair, so a swap rate near 50% is expected of any procedure that cannot see
past the symmetry, including one that breaks ties arbitrarily. (a) is therefore a check that neither
the renderers nor the method leaks a preference; on its own it says little about learned
representations. The substantive exact-symmetry test is (a″).

**(a″) Symmetric readings tie.** On every exact-symmetry pair whose selected reading is a non-trivial
image of the true reading, the true reading is also fitted by the identical procedure (the objective
diagnostic). The difference in selection score, selected minus true, is tested for equivalence to
zero with bounds of ±0.3 by two one-sided paired permutation tests across those pairs. Why 0.3: in
the confirmations, two fits of the same reading from different seeds differed by up to 0.24; 0.3 is
that rounded up, the size of difference the procedure cannot distinguish from its own noise. The
best finalist that is not an image of the true reading is reported on every pair with its deficit.

**(a′) Pooled grid swap rate.** Over the grid pairs of every condition in which the agent swap is
exact (the ladder, the overlap sweep and the richness ladder, 140 pairs), the agent swap rate is
reported with its Clopper-Pearson interval and the same equivalence test, as supporting evidence
for (a) in the other observation format. Differences between worlds are reported by an exact
Fisher-Freeman-Halton test, which does not decide whether to pool.

**(b) Near-symmetries.** Spearman's rank correlation between the violation rate of a pair's ladder
level and the pair's confusion, with the 80 ladder pairs as units, is tested one-sided in the
registered direction (confusion falls as violation rate rises) by a permutation test of level
labels across pairs. It is run twice, with confusion measured within pairs (the share of held-out
sentences decoded to the mirrored state) and across pairs (whether the pair's selected reading is
the mirrored one); the prediction is supported if either is significant after Holm correction
across the two. The ladder's symmetry costs fall in the same order as its violation rates, so on
the ladder the two predictors give identical rank tests; how well each predicts the size of the
confusion is compared descriptively, not tested.

**Rival explanation: word frequency.** A habit also changes how often each place word appears, and
candidate readings are first ranked by raw word counts, so a graded curve could come from word
frequencies alone rather than from the dynamics or the learned models. The same rank test is run on
the co-occurrence control's selected readings on the same 80 pairs (whether each reads the meadow
and the tower the other way round). If the co-occurrence control's across-pair confusion lies within
the method's 95% interval at every level, the graded result is reported as attributable to word
frequency rather than to dynamics. This study does not include a near-symmetry that changes the
dynamics while matching visit frequencies; that is a stated limitation.

**(c) Interventions.** Above the registered threshold (intervention 3, violation rate 16.7%), breaking
the symmetry must remove its confusion: the agent swap rate is tested against the exact-symmetry
rate of 50% by a one-sided exact binomial test (with 10 pairs this rejects at 1 swap or fewer;
smallest attainable p-value 0.001). The swap count is also reported against the stricter aim of
below 10%, which 10 pairs cannot establish (that would need at least 29 pairs and no swap). Below
the threshold (interventions 1 and 2), the agent swap is reported as a near-symmetry: its across-pair
confusion at the three levels, with intervals, beside the ladder's curve. **Nothing else changes:**
in the intervention worlds the place mirror and the object swap remain exact, and their swap rates
there are reported with Clopper-Pearson intervals beside the pooled grid rate of (a′). With 10 pairs
per level this part is descriptive, not a test; an equivalence test would need about 100 pairs.

**(d) Nothing else is confused.** This concerns errors in the reading, which word names which entity.
Errors in decoding particular facts of particular sentences (for example a fit that reads one agent's
hunger poorly) are reported in the per-fact confusion matrices but are not confusions in this sense.
The reading space admits only relabellings within each kind of entity (with at most one unmatched
word or entity), so confusions across kinds cannot occur by construction; (d) tests which
within-kind relabellings occur.

- *Predicted pairs:* entity pairs exchanged by an automorphism of the condition's world, or by a
  relabelling whose violation rate is below the 10% threshold.
- *Observed confusion:* for each ordered pair of same-kind entities (*i*, *j*), the share of the
  condition's pairs whose selected reading gives entity *i* the word of entity *j*.
- *Model-attributable:* a pair's reading counts unless the objective diagnostic shows it scoring
  more than 0.3 below the true reading fitted by the same procedure (an optimiser failure); optimiser
  failures are reported separately.
- *Noise floor:* in the noise-floor world, the largest observed confusion among entity pairs not
  exchanged by any relabelling with a violation rate below 10% there; the floor is the upper 95%
  Clopper-Pearson bound of that rate. (The noise-floor world's least broken relabelling has a
  violation rate of 7.8%; the entity pairs it exchanges are predicted, not part of the floor.)
- *Decision rule:* in each condition where H2 holds, the confusion of every unpredicted entity pair
  is tested against the floor by a one-sided exact binomial test, Holm-corrected across the entity
  pairs of that condition. (d) is contradicted if any test rejects.
- Agreement between prediction and observation is also reported descriptively: across entity pairs,
  Spearman's correlation between the violation rate of the relabelling that exchanges them and their
  observed confusion.

**H3 as a whole** is supported in full if (a″) shows equivalence, (b) is significant in the
registered direction, (c)'s test rejects and (d) finds no unpredicted confusion. It is contradicted
if (d) finds an unpredicted confusion, if (b) is significant in the opposite direction, or if the
intervention-3 swap rate is 50% or more. Any other outcome is reported part by part as not
supported, without being counted as either.

### 5.4 H4

Accuracy on the facts both worlds share is reported against overlap level, with uncertainty across
pairs. The levels are categorical, not points on one scale, so the result is reported level by
level.

**Graceful degradation** is tested, not assumed. At each divergent level (2, 3 and 4), shared-fact
accuracy must be at least half the identical-world accuracy: a one-sided two-sample permutation test
of the level's accuracies against half of the identical-world accuracies, Holm-corrected across the
three levels. The first clause of H4 is supported if all three reject. Accuracy *collapses at small
divergence*, contradicting H4, if at level 2 the opposite one-sided test (below half) rejects. Any
other outcome is inconclusive.

**Richness.** H4's second clause is supported if the richer world's mean per-fact accuracy is no more
than 10 points below the smaller world's: a one-sided two-sample permutation test of the difference
(richer less smaller) against -10 points. It is contradicted if, across the 30 pairs of the richness
ladder, Spearman's correlation between level and mean per-fact accuracy is negative by a one-sided
permutation test and the richer level's mean is more than 10 points below the smaller level's. The
power of these tests is not computed in advance. Exact-sentence accuracy is reported beside them.

**Scope.** The method admits at most one word that names nothing observed and one observed entity with
no word, so partial overlap is tested only at that size (levels 2-4 each differ by one object or one
kind of event per world); larger mismatches are outside this study.

### 5.5 Reference: the cipher

The cipher is deciphered by expectation-maximisation on the substitution against a trigram model
counted from a plain base-world stream (interpolated with a smoothed bigram), keeping the restart
with the highest likelihood of the ciphered stream; 10% of ciphered episodes are held out. It is
scored by the main measure, held-out sentences deciphered entirely correctly, exactly and up to the
base world's symmetries. It is the upper bound against which H3's cross-modal results are compared,
and is not itself a test.

### 5.6 Inference criteria, exclusions and missing data

- **Inference.** As stated per test; Holm correction where stated; equivalence claimed only when
  both one-sided tests reject.
- **Failed runs.** A run fails only if training breaks down: non-finite values, or a model whose
  validation loss never beats a unigram baseline. A failed pair is replaced by one with a fresh seed,
  up to 20% of a condition's pairs, and every replacement is reported. If more than 20% fail, the
  condition is reported as having failed to train and its tests are not run under the registered
  procedure; any rerun after a fix is reported as a deviation. No pair is excluded for poor
  alignment or for failing H1.
- **Crashes.** A run that stops with an error (for example running out of memory) is restarted from
  the same seed; a run that stops twice counts as a failed run.
- **If H1 fails overall,** the study does not stop. The H1 checks are rerun once, on 10 new base-world
  pairs, with a language model twice as deep and wide (12 layers, width 512, same training length).
  If they then pass, every condition is rerun with that model, reported as a registered fallback
  alongside the results under the original design; if they fail again, the study reports H1's
  failure and the remaining results without it.

### 5.7 Exploratory analyses

- **Zero-pair geometric baseline.** On every pair on which H2 is tested, the two models are also
  aligned by distribution matching alone: Wasserstein Procrustes after Schnaus et al. (2026), with no
  pairs, between the language model's states at sentence ends and the world model's states at each
  frame. Each held-out sentence is decoded to the state of the frame its mapped point lands nearest,
  and scored as the method is. Its settings are frozen (Section 6.2). Motivation: Balestriero &
  LeCun (2026b) report that with no pairs, distribution matching "barely aligns" real modalities.
- **Interventions on hidden activations** along state-probe directions (after Li et al., 2023).
- **Trusting a reading.** Across all pairs, whether the selection margin predicts that the selected
  reading is correct up to symmetry (the area under the curve of margin against correctness), and
  whether symmetric images of the selected reading tie with it while other readings trail. This
  bears on the practical question of which translations to trust when the truth is unknown.
- **What the language model knows and what alignment recovers.** The state probes of Section 5.1,
  run on every pair's language model: per-fact probe accuracy against per-fact decoding accuracy,
  across pairs, to tell facts the model encodes weakly from facts lost in the fit.
- **Which way an exact symmetry falls.** For each exact symmetry and pair, the corpora's own sampling
  asymmetry between the exchanged entities (their difference in event counts, in each stream), and
  whether the swap direction follows the asymmetries of the two streams: a test of whether the
  coin is tossed by sampling noise in the data rather than by the optimiser.
- **The cipher on every near-symmetry world.** The cipher of Section 5.5 run on the ladder and
  intervention worlds, giving a same-modality confusion curve beside the cross-modal one: the
  setting the 2026 identifiability proof covers, extended to near-symmetries.
- Every other analysis is exploratory and labelled as such.

## 6. The frozen method

### 6.1 Code and configurations

- **Code:** commit [TBD], tagged `prereg-v1`, in
  [github.com/AllomorphLabs/unsupervised-grounding](https://github.com/AllomorphLabs/unsupervised-grounding).
  The configuration paths below are relative to that repository.
- **Grid video:** `configs/grid-frozen-v2.yaml`, sha256
  `fc3d34037b8a36784dfc519d85414ec2f43d35e5cff6f80b42978e6441355217`.
- **State vectors:** `configs/stats-frozen-v2.yaml`, sha256
  `4a4debc1b92e7d3a6b8957869c7b7bbd08ca4614616d88c34b3a511a451ea99c`.
- **Model training:** `configs/lang-50k-steps.yaml` and `configs/grid-frame-model.yaml`.
- **Zero-pair baseline:** `configs/zero-pair-frozen.yaml`, sha256
  `9bc9a5078557ab4ed15b45451de4c038115408c277cae6ac812045240db1b5fe`.
- **Cipher:** `configs/cipher.yaml`.
- **Controls:** `configs/grid-frozen-v2-cooccurrence.yaml`, `configs/grid-frozen-v2-lookup.yaml` and
  their state-vector counterparts, each the frozen configuration with only the models changed.

Every run records its configuration, seeds and commit, and reproduces exactly from them; GPU
operations whose results would otherwise depend on execution order are made deterministic.

### 6.2 The method in outline

1. **Structure.** The observation stream's structure (which channels draw things, which patches are
   places, which appearances belong together) is found from the stream's own statistics, and grid
   frames are redrawn from the facts found in them. Word classes are found from the language stream
   alone. No labels or pairs are used.
2. **Candidate readings.** Readings assign each word for a thing or place to an observed entity,
   covering every relabelling, including readings in which one word names nothing observed or one
   observed thing has no word. They are ranked by raw word counts; the best 24 are screened with a
   short fit and 6 go forward.
3. **Fitting.** Each finalist is fitted by expectation-maximisation, with a particle filter driven by
   the world model and weighted by the words and the language model's sentence summaries, exact
   inference of each object's history, and split moves for facts the language barely marks; in four
   variants. The two finalists with the highest selection scores are fitted again from a second seed,
   and each keeps the better fit.
4. **Selection.** The reading with the highest selection score is the pair's mapping. The selection
   score is the fit's likelihood of 128 language episodes set aside from fitting; they come from the
   training split, never from the held-out episodes used for scoring.

The zero-pair baseline's settings were fixed on the two grid tuning pairs, where it decoded
0.01-0.03% of held-out sentences up to symmetry (chance level) in each of three forms tried.

### 6.3 Development history

The method was developed only on the pilot world (a path of four places, three objects) and worlds
derived from it. Tuning pairs: pilot state-vector pairs 0-2, lured pair 0 and grid pairs 1 and 2.
Fresh pairs used once each to confirm earlier frozen versions: grid pairs 3 and 4 (80.5% and 77.4% of
held-out sentences correct up to symmetry) and lured pair 1 (62.9%). Two faster variants of the
particle filter were tested and left out.

### 6.4 Confirmation and calibration of the final version

The final version was confirmed with pass rules fixed before each run:

- **Overlap test pair** (pilot-derived; the observer lacks one object): passed. The true reading was
  selected, every observed thing and place matched correctly and the missing object's word left
  unmatched; 62.4% of held-out sentences correct on the shared facts.
- **Grid tuning pair 1:** passed. The true reading was selected; 61.0% correct (chance 0.03%). Every
  fact was read correctly 95-99% of the time except one agent's hunger (72%): a fit can lose one fact
  while scoring as well as a fit that keeps it.
- **State vectors, lured pair 0:** passed. The true reading was selected in its agent-swapped form;
  65.8% correct up to symmetry (chance 0.04%), with the unswapped reading second, 0.17 behind in
  selection score.

**Calibration check.** The frozen grid method runs once on calibration pairs 0-2, passing if it
selects the true reading up to symmetry on at least 2 of the 3. The calibration world is used for
nothing else. If the check fails, the method is not changed to make it pass: the cause is
investigated and reported, and any change to the method is followed by a check on a newly built
calibration world before registration.

- Pair 0: passed. The selected reading was the true reading's mirror image (the quay's and the
  forge's words exchanged, an exact symmetry), decoding 78.5% of held-out sentences up to symmetry
  (chance 0.03%). Three of the six finalists were images of the true reading under the world's
  symmetries.
- Pairs 1 and 2: [TBD].

## 7. Other

- **Deviations.** Any deviation from this plan will be reported with its reason, with the
  registered analysis reported alongside.
- **Reporting.** Full confusion matrices, the objective diagnostic, every control, both observation
  formats and all null results.
- **Data and code.** The code, including the simulator, renderers and analysis, is public at
  [github.com/AllomorphLabs/unsupervised-grounding](https://github.com/AllomorphLabs/unsupervised-grounding),
  and has been since the project's first commit, so its whole development history, including the
  experiment log of every attempt, can be checked against this document. Corpus seeds, trained
  models and alignment outputs are released there with the results.
- **Use of AI tools.** AI tools assisted with code, analysis and drafting; the author takes full
  responsibility for the content.
- **Departures from the proposal's wording,** each decided before registration: consequences are
  measured from the model's own predictions rather than a fitted probe (Section 5.1), and the cipher
  is deciphered against a trigram model rather than by the main method, since a cipher has no frames
  to be read against (Section 5.5).

## References

- Balestriero & LeCun (2026b). [Platonic reasoning: open-world multimodal reasoning without training on paired data](https://arxiv.org/abs/2611.41696). Preprint.
- Li et al. (2023). [Emergent world representations: exploring a sequence model trained on a synthetic task](https://arxiv.org/abs/2210.13382).
- Schnaus, Dagès, Cremers, Wang & Isola (2026). [Shared geometry as a Rosetta stone: cross-modal alignment without paired data](https://arxiv.org/abs/2610.09411). Preprint.
- Vafa, Chen, Rambachan, Kleinberg & Mullainathan (2024). [Evaluating the world model implicit in a generative model](https://arxiv.org/abs/2406.03689). *NeurIPS 2024*.
