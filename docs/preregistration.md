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

**H1. The language model encodes world state.** H1 is a manipulation check: it confirms that the
language model has learned the world it describes, which H2 and H3 presuppose; it is not itself a
contribution. *Prediction:* each fact of the world state is read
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
near-symmetry rises as its violation rate falls, along one curve whatever kind of entity it
exchanges and however it is broken; (c) breaking a symmetry beyond a registered
violation rate removes its confusion and leaves the others unchanged; (d) above the noise floor,
confusions are predicted by the computed symmetries and near-symmetries. *Falsified if*
model-attributable errors above the noise floor fall outside the predicted symmetries and
near-symmetries; or confusion does not rise as violation rate falls, or follows a different curve for different
kinds of entity; or a confusion persists after
its symmetry is broken beyond the registered amount. "In proportion" is tested as a monotone
relationship (a rank correlation); no functional form is registered. Whether one curve serves
every kind of entity is tested by a falsification test whose resolution is stated in Section 3.3:
it can detect large differences between kinds, not small ones. Section 5.3 sets out which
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

A relabelling counts as a **near-symmetry** only if its symmetry cost is finite: it never makes an
event the world can produce impossible. Exchanging the jar (which breaks) with the bead (which never
does) has a violation rate of only 4.3% in the base world, because the events that tell the two
apart are rare, but its cost is infinite: a single break settles which is which. Such relabellings
are not near-symmetries, and their confusion is not predicted.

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
| Flow 1 | both agents, leaving the meadow, prefer the ford, and leaving the tower, prefer the well, weight 11/10 | place mirror | 1.2% | 0.0012 |
| Flow 2 | weight 3/2 | place mirror | 5.3% | 0.0217 |
| Flow 3 | weight 3 | place mirror | 14.5% | 0.1587 |
| Objects 1 | agents take the bead more readily than the pin, weight 5/4 | object swap | 1.1% | 0.0014 |
| Objects 2 | weight 9/4 | object swap | 4.4% | 0.0205 |
| Objects 3 | weight 10 | object swap | 11.9% | 0.1578 |

**Three kinds of entity, two ways of breaking, matched costs.** The ladder breaks the place mirror
through a habit that also makes the meadow, and its word, more frequent. The flow worlds break the
same mirror through the dynamics alone: a drift one way round the ring, with the meadow and the
tower visited, and gone to, exactly equally often (computed), so word frequencies cannot tell them
apart. The object worlds break the object swap and the interventions the agent swap. The levels were
chosen so that each kind has a world at symmetry costs of about 0.001, 0.02 and 0.16, so the
confusions of different kinds can be compared at matched cost. At matched cost the violation rates
differ (for example 11.9% for objects 3 against 14.7% for ladder 3), so the two scores make
different predictions across kinds. In every world, the symmetries not broken by design stay exact
(violation rate 0, computed).

**What an ideal observer could tell apart.** The symmetry cost is the evidence, in nats per step,
that the world's own trajectories give against the relabelled world. Over a pair's training corpus
(45,000 episodes, about 1.8 million steps) this evidence is at least 2,000 nats at every level, so
an observer that knew the dynamics exactly would resolve every near-symmetry here. Over the 128
selection episodes (about 5,100 steps) it is about 6-12 nats at the weakest levels (ladder 1, flow
1, objects 1, intervention 1), 105-125 at the middle levels and 690-1,700 at the strongest. Per
selection episode, the unit of the selection score (Section 6.2), that is about 0.05-0.1, 0.8-1.0
and 5-13 nats, so the weakest levels lie below the 0.3 tolerance of Section 5.3 (a″). Confusion at
the weakest levels therefore reflects how the procedure uses limited evidence, not information
missing from the data, and is interpreted as such.

The registered threshold for the interventions is a violation rate of 10%: interventions 1 (2.2%)
and 2 (7.1%) lie below it, intervention 3 (16.7%) above it. Why 10%: in a pilot-derived world the
method confused near-symmetries with violation rates of 3-5% and resolved those of 25% or more, so
10% lies between the two.

**Noise-floor world.** The base world with agent A preferring the ford (weight 3), both agents
preferring the meadow (weight 3), and object-specific rates of being taken (1, 3, 9, 27) and dropped
(27, 9, 3, 1) for the jar, pear, bead and pin. Every relabelling is at least 7.8% from being a
symmetry, and every one with finite symmetry cost at least 10.6%, so it has no near-symmetry below
the 10% threshold.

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
  frame statistics, with no trained model (`grounding.runs.pair --control cooccurrence`). With no
  sentence summaries, every stage reads the words alone.
- *Lookup-table world model:* the frozen method with the world model replaced by counted transitions
  of the observation stream, the language model kept (`grounding.runs.pair --control lookup`).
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

**Transpositions.** Every exchange of two agents, two places or two objects in every world above
has its violation rate and symmetry cost computed and published with this pre-registration
(`docs/worlds/transpositions.json`, made by `scripts/worlds/transpositions.py`); these fix which
confusions H3 (d) counts as predicted.

**Renderer checks.** Every symmetry above has been verified to survive both renderers: all word
stems have the same length, and grid colours and patches are assigned at random per pair, so that
rendering commutes with every relabelling. Stems are drawn afresh for every pair, so any effect of the
English-distance filter on one entity's word rather than another's is itself random across pairs.

### 2.4 Conditions

| Condition | Observation format | World(s) | Pairs | Tests |
|---|---|---|---|---|
| Exact symmetries | state vectors | base | 132 | H2; H3 (a) |
| Near-symmetry ladder | grid video | ladder 1-4 | 15 per level | H2; H3 (b) |
| Flow mirror | grid video | flow 1-3 | 15 per level | H2; H3 (b) |
| Object ladder | grid video | objects 1-3 | 15 per level | H2; H3 (b) |
| Interventions | grid video | intervention 1-3 | 10 per level | H2; H3 (b), (c) |
| Noise floor | grid video | noise-floor world | 10 | H2; H3 (d) |
| Overlap sweep | grid video | levels 1-4 | 10 per level | H4 |
| Richness ladder | grid video | smaller, richer (base: overlap level 1) | 10 per level | H4 |
| H1 checks | language models | base, scrambled, grammar-only | 10 each | H1 |
| Scrambled-world control | grid video | scrambled world | 10 | H2 control |
| Cipher | language only | base | 10 | reference for H3 |
| Calibration | grid video | calibration world | 3 | method check (not a test) |
| Rehearsal | grid video; state vectors | rehearsal world | 1 each | size check (not a test) |

The co-occurrence control runs on every pair of every condition. The scrambled-world control's
alignment runs on 10 grid-video pairs. The lookup-table control runs on the first 10 pairs of ladder
level 1 (grid video), for the secondary test of Section 5.2. In total: 395 trained model pairs (132
state-vector, 263 grid-video), 10 grammar-only language models and 10 cipher pairs (language only),
besides the two rehearsal pairs.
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
   with each agent and object at a uniformly random place, independently, no object held or broken
   and no agent hungry.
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
tested for a swap rate of 50% on the same pairs, and (a) holds only if all three pass: an
intersection-union test, so each is tested at $\alpha = 0.05$ per side without correction. With
exact binomial two one-sided tests and bounds of 35% and 65%, 132 pairs give power 0.93 for each
symmetry if its true rate is 50%, and 0.81 for all three to pass if the three fall independently
(each entity's word is drawn independently, so they should). 100 pairs would give 0.81 for each but
only 0.53 for all three.

**H2.** Not limiting. Between-pair standard deviations of accuracy were 13.8 points on state vectors
(3 pilot pairs) and about 2 points on grid video (2 fresh pairs, too few to rely on). Simulated
one-sided permutation tests against a co-occurrence control near 0.5% have power near 1 from 5 pairs.

**H3 (b) (15 pairs per level of the ladder, the flow mirror and the object ladder; 10 per
intervention level; 195 pairs).** Power was simulated for the pooled tests of Section 5.3 (b), with
each pair counted as confused or not, under assumed curves (scenarios, not measurements) in which
confusion falls from 50% towards 0 as a logistic function of the log violation rate, reaching
half-way (25%) at a violation rate of 2%, 5% or 10% (scenarios, not measurements; 200-300
simulated studies each; `scripts/power/h3b_power.py`, output in `docs/worlds/h3b-power.txt`).

- *Graded confusion (pooled rank test):* power 0.97-1.00 in every scenario.
- *One curve:* when one curve holds, the test rejects wrongly in 3-6% of simulated studies. Its
  power to detect one kind lying off the curve, simulated for the object ladder behaving as if its
  violation rates were *k* times their computed values, is 0.15-0.19 at *k* = 2, 0.26-0.42 at *k* =
  3, 0.57-0.62 at *k* = 5 and 0.82-0.92 at *k* = 10. The violation rates here span a factor of
  about 20, so the test can detect a kind lying off the curve by most of that range, not modest
  differences. It is a falsification test of coarse resolution, and passing it is reported as
  such. Detecting modest differences between kinds would need several times
  as many pairs, beyond the compute budget.

The within-pair measure is reported beside the across-pair one; with one reading selected per pair
it carries little extra information, so no power is claimed for it.

**Other conditions (10 pairs each).** Power analyses were run only for H2 and H3 (a) and (b). Every
other condition has 10 pairs, the floor the proposal sets per condition; each of their tests below is
chosen to be able to reach significance at that size, and its smallest attainable p-value is stated.

### 3.4 Stopping rule

Sample sizes are fixed in advance. Every registered pair is run and reported; no condition is
stopped early or extended on the basis of its results.

## 4. Variables

### 4.1 Manipulated variables

- **World:** base; ladder level (mirror weight 11/10, 3/2, 3, 5); flow level (weight 11/10, 3/2,
  3); object level (take weight 5/4, 9/4, 10); intervention level (agent weight 5/4, 2, 5);
  noise-floor world; overlap level (1-4); richness level (smaller, richer); calibration and
  rehearsal worlds.
- **Observation format:** state vectors (exact-symmetry condition) or grid video (all others).
- **Model:** the trained models, or their replacement in the co-occurrence and lookup-table
  controls; the base language stream, or the grammar-only or scrambled-world stream (H1).

### 4.2 Measured variables

- **Decoded state** of each held-out sentence (from the selected reading's fit).
- **Selected reading:** which word names which entity.
- **Selection scores** of every reading the search fitted from cold (each pass's reading and both
  readings of every undecided swap), the margin of every swap it tested, and the selection score of
  the true reading fitted from cold by the identical procedure (the objective diagnostic). The
  diagnostic is run on every pair whose selected reading is not the true reading, where H3 (a″) and
  (d) need it, and on the first 3 pairs of every condition by pair number whatever their result, as a
  baseline for how close the method's fits come to the true reading's when it is right. On a pair
  whose selected reading is the true reading it would only repeat that reading's fit, so it is not
  run on the others. Fits are deterministic (Section 6.2), so where the search already fitted the
  true reading from cold, that fit is used and not repeated.
- **Language-model measures (H1):** hidden states at sentence ends; next-sentence probabilities.
- **Screening record:** the rank of the true reading, and of each of its images under the world's
  symmetries and near-symmetries, in the word-count ranking, and whether each was within the
  search's reach (Section 6.2).

### 4.3 Indices

- **Accuracy:** the share of held-out sentences decoded to exactly the true state, with every fact
  correct. **Up to symmetry:** a sentence counts as correct if the decoded state equals any image of
  the true state under the world's automorphism group (the base group for the scrambled world). For
  the overlap sweep, computed on the facts both worlds share, and up to every relabelling generated
  by both worlds' automorphisms (entities matched by name): where the two worlds differ, each can
  make entities interchangeable that the other tells apart (at level 4 the language world's well
  and ford, the observation world's jar, bead and pin), and neither stream can then tell them
  apart.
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
- **Selection margin:** the smallest margin by which the search rejected a swap leading to a reading
  that is not one of the selected reading's images under the world's symmetries.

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
control alone. The Holm family is the 15 conditions in which H2 is tested: the exact-symmetry condition, the four
ladder levels, the three flow levels, the three object levels, the three intervention levels and the
noise-floor world. With 10 pairs the paired test's smallest attainable p-value, 1/1024, lies below
the strictest Holm level (0.05/15). Why 20 points:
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
with bounds of 35% and 65%, $\alpha = 0.05$ per side (equivalently, the 90% Clopper-Pearson
interval lies inside the bounds). (a) holds only if all three symmetries show equivalence, an
intersection-union test, so no correction across them is needed. A swap
rate outside 35-65% means one naming is chosen nearly twice as often as the other, which would show
that the data or the method systematically favours one assignment; a preference smaller than that
is treated as none. With 132 pairs all three pass with power 0.81 if each true rate is 50%
(Section 3.3).
If neither the equivalence test nor a two-sided test of 50% is significant, the result is
inconclusive; a significant two-sided test with the equivalence test failing contradicts (a).
A swap is counted by the reading a pair ends with, whatever the margin of the search's own test of
it (at the main worlds' size the same exact symmetry was decided at 12 standard errors in one run and
left undecided in a run differing only by rounding).
**Within each pair**, partial confusion is checked with episodes as the unit: a pair passes if at
least 95% of its 300 scored episodes take the same naming of the symmetric entities, and the
within-pair prediction holds if at least 90% of the counted pairs pass.

**What (a) can and cannot show.** The vocabulary, the token numbering and the observation key are
drawn afresh for every pair, so a swap rate near 50% is expected of any procedure that cannot see
past the symmetry, including one that breaks ties arbitrarily. (a) is therefore a check that neither
the renderers nor the method leaks a preference; on its own it says little about learned
representations. The substantive exact-symmetry test is (a″).

**(a″) Symmetric readings tie.** On every exact-symmetry pair whose selected reading is a non-trivial
image of the true reading, the selected reading and the true reading are both fitted from cold by the
identical procedure, so neither score was chosen for being high. Fits are deterministic (exact EM,
Section 6.2), so no seeds are involved, and when the search's own test of the swap was undecided these
are the two equal-footing fits that settled it, whose difference the search records. The
difference in selection score (selected minus true, in nats per selection sentence) is
tested for equivalence to zero with bounds of ±0.3 by two one-sided paired permutation tests across
those pairs. Why 0.3: [TBD: to be re-derived for the exact method. The earlier bound was the largest
difference between two fits of one reading from different seeds (0.24, rounded up), and exact EM has
no seed noise. On the tuning pairs and the rehearsal world the two namings of the agents' exact
symmetry differed by 0.023 and 0.081 nats in cold fits.] The registered test uses the state-vector pairs. As supporting
evidence in the other format, the same comparison is made on up to 30 grid pairs whose agent swap
is exact and whose selected reading is a non-trivial image of the true reading, taken in a fixed
order (ladder level 1, then overlap level 1, then the richness ladder, each by pair number). The
smallest margin by which the search rejected a reading that is not an image of the true reading is
reported on every pair.

**(a′) Pooled grid swap rate.** Over the grid pairs of every condition in which the agent swap is
exact (the ladder, the overlap sweep and the richness ladder, 140 pairs), the agent swap rate is
reported with its Clopper-Pearson interval and the same equivalence test, as supporting evidence
for (a) in the other observation format. Differences between worlds are reported by an exact
Fisher-Freeman-Halton test, which does not decide whether to pool.

**(b) Near-symmetries.** The units are the 195 pairs of the ladder, flow, object and intervention
conditions. Each pair's near-symmetry is the relabelling its world breaks by design, scored by its
violation rate (primary) and its symmetry cost (secondary).

- *Graded confusion (the confirmatory test).* Spearman's rank correlation between a pair's violation
  rate and its confusion, pooled over all 195 pairs, is tested one-sided in the registered direction
  (confusion falls as violation rate rises) by a permutation test of the scores across pairs. It is
  run with confusion measured across pairs (whether the pair's selected reading is the relabelled
  one) and within pairs (the share of held-out sentences decoded to the relabelled state); this part
  is supported if either is significant after Holm correction across the two. The same tests are
  reported for each kind of breaking separately, untested.
- *One curve (a falsification test).* A logistic regression of across-pair confusion on the log
  violation rate is compared, by a likelihood-ratio test on 3 degrees of freedom, with one that adds
  a separate intercept for each kind of breaking (ladder, flow, objects, interventions). The
  one-curve prediction is contradicted if the intercepts improve the fit at $\alpha = 0.05$. The
  test's resolution is coarse (Section 3.3): passing it rules out only large differences between
  kinds, and is reported as that, with each kind's fitted offset and its 95% interval, not as
  showing that one curve holds. If either regression does not converge because some kind is never
  or always confused, Firth's penalised likelihood is used for both.
- *Which score predicts better.* Both regressions are also fitted on the log symmetry cost, and the
  two scores' fits are compared by log-likelihood, descriptively. The levels were matched on cost,
  so at matched cost the kinds' violation rates differ; this is where the two scores can disagree.

**Screening.** Candidate readings are ranked by word statistics before any fit, and the search tests
only the swaps that lead to readings among the best ranked (Section 6.2), so a relabelled reading
could lose by never being tested rather than by losing to the models. (b) is repeated on the pairs in
which the relabelled reading was within the search's reach (one swap from a reading the search held),
and reported beside the registered test; if the two differ in significance, that is reported as an
effect of the screen.

**Rival explanation: word frequency.** The ladder's habit and the object worlds' take rates also
change how often the words involved appear, and candidate readings are first ranked by raw word
counts, so a graded curve could come from word frequencies alone rather than from the dynamics or
the learned models. Two checks address this. First, the flow worlds keep how often the meadow and
the tower are visited and gone to exactly equal, so word frequencies give no grading there: the
across-pair rank test of (b) is repeated on the 45 flow pairs alone, one-sided, and if it is
significant, grading that frequencies cannot explain is shown (no power is claimed for this test on
its own). Second, the same rank test is run on the co-occurrence control's selected readings in
every condition of (b); if the control's across-pair confusion lies within the method's 95%
interval at every level of a condition, that condition's grading is reported as attributable to
word frequency.

**(c) Interventions.** Above the registered threshold (intervention 3, violation rate 16.7%), breaking
the symmetry must remove its confusion: the agent swap rate is tested against the exact-symmetry
rate of 50% by a one-sided exact binomial test (with 10 pairs this rejects at 1 swap or fewer;
smallest attainable p-value 0.001). The swap count is also reported against the stricter aim of
below 10%, which 10 pairs cannot establish (that would need at least 29 pairs and no swap). Below
the threshold (interventions 1 and 2), the agent swap is reported as a near-symmetry: its across-pair
confusion at the three levels, with intervals, beside the other kinds' curves; all three levels are
also part of (b)'s pooled tests. **Nothing else changes:**
in the intervention worlds the place mirror and the object swap remain exact, and their swap rates
there are reported with Clopper-Pearson intervals beside the pooled grid rate of (a′). With 10 pairs
per level this part is descriptive, not a test; an equivalence test would need about 100 pairs.

**(d) Nothing else is confused.** This concerns errors in the reading, which word names which entity.
Errors in decoding particular facts of particular sentences (for example a fit that reads one agent's
hunger poorly) are reported in the per-fact confusion matrices but are not confusions in this sense.
The reading space admits only relabellings within each kind of entity (with at most one unmatched
word or entity), so confusions across kinds cannot occur by construction; (d) tests which
within-kind relabellings occur.

- *Predicted pairs:* entity pairs exchanged by an automorphism of the condition's world (in the
  overlap sweep, of either world); by the
  relabelling the condition's world breaks by design (at any level, since (b) predicts its
  confusion); or by any other near-symmetry (finite symmetry cost) whose violation rate is below
  the 10% threshold, as listed in the transposition table (Section 2.3).
- *Observed confusion:* for each ordered pair of same-kind entities (*i*, *j*), the share of the
  condition's pairs whose selected reading gives entity *i* the word of entity *j*.
- *Model-attributable:* a pair's reading counts unless the objective diagnostic shows it scoring
  more than 0.3 below the true reading fitted by the same procedure (an optimiser failure); optimiser
  failures are reported separately.
- *Noise floor:* in the noise-floor world, the observed confusion pooled over every ordered
  same-kind entity pair not predicted there (confused entity pairs over all such entity pairs in
  all 10 pairs); the floor is the upper 95% Clopper-Pearson bound of that pooled rate, treating the
  entity pairs as independent (an approximation, since one reading covers them all). Pooling avoids
  taking the largest of many small rates, which would overstate the floor. (The noise-floor world's least broken relabelling, exchanging the jar
  and the pear, has a violation rate of 7.8% but infinite symmetry cost, so it is not a
  near-symmetry; no same-kind pair there is predicted, and every one counts towards the floor.)
- *Decision rule:* in each condition of H3 (a)-(c) in which H2 holds, the confusion of every
  unpredicted entity pair is tested against the floor by a one-sided exact binomial test,
  Holm-corrected across the entity pairs of that condition. (d) is contradicted if any test
  rejects. In the overlap sweep and the richness ladder, where H2 is not tested, unpredicted
  confusions are reported descriptively.
- Agreement between prediction and observation is also reported descriptively: across entity pairs,
  Spearman's correlation between the violation rate of the relabelling that exchanges them and their
  observed confusion.

**H3 as a whole** is supported in full if (a″) shows equivalence, (b)'s graded test is significant
in the registered direction and its one-curve test does not reject, (c)'s test rejects and (d)
finds no unpredicted confusion. It is contradicted if (d) finds an unpredicted confusion, if (b)'s
graded test is significant in the opposite direction, if its one-curve test rejects, or if the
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
base world's symmetries. It is a same-modality reference for H3's cross-modal results, not an upper
bound (a stronger cipher solver could do better), and is not itself a test.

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
  failure and the remaining results without it. The larger model needs about eight times the
  computation per training step; its extra cost, estimated from that and not measured, is about 4
  GPU-hours per pair (eight times the 31 minutes the language model now takes), which may be more
  than the budget allows for every condition [TBD: checked against the final count of pairs]. Reruns therefore
  go in a fixed order until the budget is spent: the H3 conditions (exact symmetries, ladder, flow,
  objects, interventions, noise floor), then the H2 controls, then the H4 conditions. Conditions
  not rerun are reported under the original design only.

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
- **Where the coin is tossed.** Every source of randomness has its own seed, and every stage
  reproduces exactly, so they can be varied one at a time. On the first 4 exact-symmetry pairs by
  pair number, the pair is rerun twice with new training seeds (same corpora); the search is
  deterministic, so given the trained models it makes the same choice every time. For each exact
  symmetry, the share of reruns in which the swap changes direction against the across-pair rate of
  50%: how much of the symmetric choice is made by the data and how much by training. About 12
  GPU-hours.
- **Exact counterfactuals.** On the first 4 exact-symmetry pairs by pair number, the language
  corpus is regenerated from the same seeds with the two agents' labels exchanged in a fixed share
  of episodes, chosen to reverse its sampling asymmetry between them, and the models retrained and
  the search rerun. With everything else reproduced exactly, any change in the agent swap's
  direction is caused by that edit alone: a causal version of the previous analysis. About 15
  GPU-hours.
- **The cipher on every near-symmetry world.** The cipher of Section 5.5 run on the ladder, flow,
  object and intervention worlds, giving a same-modality confusion curve beside the cross-modal one: the
  setting the 2026 identifiability proof covers, extended to near-symmetries.
- Every other analysis is exploratory and labelled as such.

## 6. The frozen method

### 6.1 Code and configurations

- **Code:** commit [TBD], tagged `prereg-v1`, in
  [github.com/AllomorphLabs/unsupervised-grounding](https://github.com/AllomorphLabs/unsupervised-grounding).
  The configuration paths below are relative to that repository.
- **Alignment (the exact method):** `configs/exact-method.yaml` for grid video and
  `configs/exact-method-state.yaml` for state vectors (the same with the stream's structure found by
  its statistics), run by `grounding.align.exact.run` with `--sampler v2 --fused --estep exact
  --settled 10` and each pair's models named by `--lang-model` and `--frame-model`; sha256 [TBD].
  [TBD: the state-vector check on a tuning pair.]
- **Model training,** each for a fixed number of steps, in PyTorch's deterministic mode, so a
  trained model reproduces bit for bit: `configs/lang-v5.yaml` (the language model, 50,000 steps)
  and `configs/grid-frame-model-v2.yaml` (the grid frame model, 20,000 steps), sha256 [TBD]; for state
  vectors `configs/state-frame-model.yaml`, sha256
  `325ec350a5bd0fcff165575fa8b8c4e0e355c7d4f3663cd95ec6ecc4ed86788a` [TBD: whether it takes the same
  speed settings].
- **Zero-pair baseline:** `configs/zero-pair-frozen.yaml`, sha256
  `9bc9a5078557ab4ed15b45451de4c038115408c277cae6ac812045240db1b5fe`.
- **Cipher:** `configs/cipher.yaml`, sha256
  `75d9c7eaa2cd20de74c30018c3420ed6e470c1036d92baf339852f4b7ece8707`.
- **Controls,** each the method's configuration with only the models changed, through the same
  runner: the lookup-table control with `--frame-model counts` (counted transitions of the observation
  stream in place of the frame model), and the co-occurrence control with `--lang-model none` as well
  (no trained model: no sentence summaries and no prior, so every stage reads the words alone).

Every run records its configuration, seeds and commit, and reproduces exactly from them; GPU
operations whose results would otherwise depend on execution order are made deterministic.

### 6.2 The method in outline

1. **Structure.** The observation stream's structure (which channels draw things, which patches are
   places, which appearances belong together) is found from the stream's own statistics, and grid
   frames are redrawn from the facts found in them. Word classes are found from the language stream
   alone. No labels or pairs are used.
2. **The world's graph.** The frame model decides which changes between world states are possible:
   from each state, every kind of change it gives more than a thousandth of that state's most likely
   change is kept. On the rehearsal world this gives 124,743 states and 1.5 million changes.
3. **Candidate readings.** Readings assign each word for a thing or place to an observed entity,
   covering every relabelling, including readings in which one word names nothing observed or one
   observed thing has no word. They are ranked by how well raw word counts agree with the frames'
   statistics.
4. **Fitting a reading.** Each episode's history is inferred exactly, by forward-backward over the
   graph. Under the reading, expectation-maximisation with exact expected counts learns how each fact
   is put into words, and a summary model learns how the language model's sentence summaries follow
   from the state; a sentence that arrives by a change also carries that change's own effect. Things
   of the same structural kind share how they are worded, with the pairing of their appearances
   chosen by the words alone, and the language model's own responses to swapped words supply a prior
   (an interventional cancellation matrix). Eight rounds use the words alone, then three use the
   summaries too.
5. **Search.** The best-ranked reading is fitted. Every swap of two names that leads to another of the
   best 32 readings is tested: the fit is moved to the swapped reading with the two names' facts
   reset and briefly refitted, against a control refitted with the same reset. A swap is kept if it
   wins by more than three standard errors (a paired bootstrap over the selection episodes) and
   rejected if it loses by more. Anything closer is undecided, and is settled by evidence: both
   readings are fitted from cold, and the one with the higher selection score is kept. The search
   makes up to two passes; a swap rejected by more than ten standard errors is not tested again while
   its two names stay where they were.
6. **Selection score.** The fit's log-likelihood of 128 language episodes set aside from fitting,
   averaged per sentence, in nats; they come from the training split, never from the held-out
   episodes used for scoring.

The zero-pair baseline's settings were fixed on the two grid tuning pairs, where it decoded
0.01-0.03% of held-out sentences up to symmetry (chance level) in each of three forms tried.

### 6.3 Development history

The method was developed on the pilot world (a path of four places, three objects) and worlds
derived from it. Tuning pairs: pilot state-vector pairs 0-2, lured pair 0 and grid pairs 1 and 2,
and, for the exact method, grid-facts pairs 1 and 2.

**An earlier version (v2), now superseded.** A particle-filter decipherment with screening of 24
readings and six finalists was frozen and confirmed: fresh grid pairs 3 and 4 (80.5% and 77.4% of
held-out sentences correct up to symmetry), lured pair 1 (62.9%), an overlap test pair (passed: the
missing object's word left unmatched, 62.4% on the shared facts), grid tuning pair 1 (passed, 61.0%)
and state-vector lured pair 0 (passed, 65.8%, agent-swapped). Its calibration check passed on
calibration pairs 0 and 1 (78.5% and 78.5%). Its search could not be afforded at the main worlds' size
(experiment log, entries 124-125).

**The exact method (experiment log, entries 126-134).** The alignment was rebuilt to infer exactly
over the world's graph. It was developed on the grid-facts tuning pairs and, for its cost and its
behaviour at the main worlds' size, on pair 0 of the rehearsal world, which had been declared spent
when first used (technical decision 44; the frozen run was reserved for its fresh pair 1, which has
not been aligned). End to end, with no
truth in the method: pair 1 the true reading up to its agents' exact symmetry, 86.6%; pair 2 the
same, 86.4%; the rehearsal pair the true reading, 84.9% (every fact 0.96 or better), its search
taking 53 minutes.

### 6.4 Confirmation and calibration of the final version

[TBD: the method changed completely after the earlier version's calibration, so, as the rule below
requires, it is checked on a newly built calibration world. For the check at the main worlds' size a
new rehearsal world is also built, a stronger check than a fresh pair of the first rehearsal world,
whose pair 0 the exact method was developed on; the first world's reserved pair 1 stays unused.]

**Confirmation.** The frozen method runs once on fresh grid-facts pairs, with pass rules fixed before
the run: [TBD].

**Calibration check.** The frozen method runs once on calibration pairs 0-2 of a newly built
calibration world, passing if it selects the true reading up to symmetry on at least 2 of the 3. The
calibration world is used for nothing else. If the check fails, the method is not changed to make it
pass: the cause is investigated and reported, and any change to the method is followed by a check on
a newly built calibration world before registration.

- Pairs 0-2: [TBD].

**Rehearsal at main size.** The main worlds are larger than the tuning worlds. Before registration the
frozen method is run once, unchanged, on one pair in each format of a new rehearsal world built to the
main worlds' size and make-up but to a different shape. It checks the method's cost and that it reads a
world of this size; it is not a test, and the rehearsal world is used for nothing else. If it fails to
read the world, the method is not changed to make it pass: the result is reported, and any change would
need a new calibration world and a new rehearsal world.

- Grid video: [TBD]. State vectors: [TBD].

## 7. Other

- **Deviations.** Any deviation from this plan will be reported with its reason, with the
  registered analysis reported alongside.
- **Reporting.** Full confusion matrices, the objective diagnostic, every control, both observation
  formats and all null results.
- **Data and code.** The code, including the simulator, renderers and analysis, is public at
  [github.com/AllomorphLabs/unsupervised-grounding](https://github.com/AllomorphLabs/unsupervised-grounding),
  and has been since the project's first commit, so its whole development history, including the
  experiment log of every attempt, can be checked against this document. Corpus seeds, trained
  models and alignment outputs are released there with the results, with a manifest of every pair's
  fingerprint (`grounding.runs.fingerprint`: hashes of its corpora, trained weights, search outputs
  and scores), so that anyone can rerun any pair and check it bit for bit on the same kind of GPU
  and software. A test runs a small pair through the whole pipeline and compares its fingerprint
  with one recorded at registration (`tests/runs/test_fingerprint_pipeline.py`); any code change
  after registration must leave it unchanged, which shows that the change alters no result.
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
