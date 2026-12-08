# Predicting the Limits of Unsupervised Grounding: Pre-registration

**Shane Armstrong**, Allomorph Labs

Pre-registration · 8 December 2026

*Registered on the Open Science Framework before any main condition runs; the code commit it names is
tagged `prereg-v1` in the project repository. The study's background is set out in the accompanying
[research proposal](proposal.md), but this document is meant to be read on its own. Every rule here
was fixed before any data from the main conditions existed.*

## In brief

A simulated world produces two data streams that share no episodes: sentences in an invented
language, and silent recordings (grid video, or plain lists of facts). One model is trained on each.
A decipherment procedure then works out which word names which agent, object or place, with no
translated examples. Because the world is built, we know the right answer, and we also know in
advance which entities the world makes interchangeable.

The main prediction is that the procedure's mistakes are exactly the ones the world's symmetries
force: interchangeable entities get swapped about half the time, entities that are only nearly
interchangeable are confused more often the more nearly they are, and nothing else is confused
beyond a measured noise floor. This document fixes, before any main data exist, every world,
condition, sample size, test and threshold, and the exact code that will be run.

**Terms used throughout.**

- **Reading:** an assignment of each word for an agent, object or place to an entity of the
  observation stream.
- **Pair:** one independently drawn pair of data streams, the two models trained on them, and their
  alignment. The unit of analysis.
- **Automorphism (exact symmetry):** a relabelling of entities that leaves the world's rules,
  including every probability, exactly unchanged.
- **Near-symmetry:** a relabelling that almost leaves the rules unchanged and never makes a possible
  event impossible.
- **Violation rate** and **symmetry cost:** two scores of how far a relabelling is from being a
  symmetry (Section 2.3).
- **Selection score:** how well a fitted reading predicts language episodes held aside from fitting,
  in **nats per sentence**. Every score difference in this document is in nats per sentence.
- **Fitted from scratch:** a reading fitted by the method's full fixed schedule, starting from no
  previous fit.
- **Tuning pairs:** pairs 1 and 2 of the pilot-derived grid-video world, on which the method was
  developed.

## 1. Study information

### 1.1 Description

A simulated world produces two independent data streams: descriptions in an invented language, and
silent observations rendered as grid video (with lists of facts, "state vectors", as a comparison
format). A next-token language model is trained on the first and a next-frame world model on the
second, each from scratch and from independently generated episodes. The two are aligned with no
paired data by decipherment, and every resulting reading is scored against the simulator's ground
truth.

Unpaired alignment can identify meaning only up to the world's automorphisms. Because the world is
built, its automorphisms and near-automorphisms are computed before any model is trained. This study
tests whether alignment errors follow them exactly, whether near-symmetries are confused in
proportion to how nearly they hold, whether breaking a symmetry removes only its own confusion, and
how alignment degrades when the two streams describe partly different worlds.

### 1.2 Hypotheses

**H1. The language model encodes world state.** H1 is a manipulation check. It confirms that the
language model has learned the world it describes, which H2 and H3 presuppose; it is not itself a
contribution.

- *Prediction:* each fact of the world state is read from the language model more accurately than
  from a model of the grammar-only control; and the model's predictions of causal consequences and
  its continuations distinguish world states better than those of a model of the scrambled-world
  control.
- *Supported* if the state probes pass for every fact and at least one of the two scrambled-world
  measures passes. *Falsified* if the state probes fail for any fact, or if both scrambled-world
  measures fail. The two scrambled-world measures are two views of one property, knowledge of the
  world's dynamics, which is why one passing is enough. Each is reported separately.

**H2. The two models can be aligned with no paired data.** *Prediction:* accuracy up to symmetry on
held-out sentences exceeds both the co-occurrence control and the scrambled-world control by at
least the registered margin (Section 5.2). *Falsified* if it does not.

**H3. Residual errors follow the world's symmetries, and near-symmetries are confused in proportion
to how nearly they hold.** Predictions:

- (a) each exact symmetry is resolved either way with equal probability across independent pairs,
  and is not partly confused within a pair;
- (b) confusion of a near-symmetry rises as its violation rate falls, along one curve whatever kind
  of entity it exchanges and however it is broken;
- (c) breaking a symmetry beyond a registered violation rate removes its confusion and leaves the
  others unchanged;
- (d) above the noise floor, confusions are predicted by the computed symmetries and
  near-symmetries.

"In proportion" is tested as a monotone relationship (a rank correlation); no functional form is
registered. Whether one curve serves every kind of entity is tested by a falsification test whose
resolution is stated in Section 3.3: it can detect large differences between kinds, not small ones.
Section 5.3 sets out which outcomes support, contradict or leave each part unresolved.

**H4. Alignment degrades gracefully as the described and observed worlds diverge, including when
each describes things the other lacks.** *Prediction:* accuracy on the facts both worlds share stays
above half its identical-world value at each level of divergence, and does not fall as worlds become
richer. *Falsified* if accuracy collapses at small divergence, or falls as worlds become richer.

H3 is the main hypothesis and H2 its precondition. The tests in Section 5 are confirmatory;
everything else is exploratory and reported as such.

## 2. Design plan

### 2.1 Study type

A computational experiment on simulated data. The unit of analysis is an **independent pair**: one
independently drawn corpus pair (language and observation streams), one trained model pair and its
alignment. The method has no restarts; if any stage were ever repeated within a pair, its results
would be summarised and never counted as independent observations.

### 2.2 Blinding

The ground truth of every pair (the vocabulary's meanings, the observation stream's drawing key and
every episode's true states) is written to a separate hidden directory. The training and alignment
code never reads it, which is enforced by automated tests. The scoring code refuses to analyse any
main condition until a lock file records the commit at which this pre-registration was published.
Alignment selects its reading with no access to the truth; scoring happens only afterwards. The
measures that need the truth (the objective diagnostic, the resolution fits of Section 5.3 (a2), the
classification of each reading's swaps, within-pair consistency, the screening record and graph
coverage) are computed in the scoring stage, after the pair's reading is fixed, and cannot change
it.

### 2.3 Worlds

All main conditions use worlds built for this study. They share no world with those on which the
method was developed.

**Dynamics.** At each step one agent, chosen uniformly at random, acts. It moves to a neighbouring
place, takes an object at its place if its hands are empty, drops what it holds, eats if hungry (at a
feeding place, or an edible object it holds), or waits. It chooses uniformly among its legal
actions, weighted by any habits it has. A fragile object breaks when dropped, and an eaten object is
used up. An agent that acts without eating and is not hungry becomes hungry with probability 1/5. All
probabilities are exact fractions.

**Base world.** Four places on a ring (the well, the meadow, the ford and the tower), with feeding at
the well; two agents with identical rules; four objects: a jar (breaks when dropped), a pear
(edible), and a bead and a pin with identical roles. It has 129,024 reachable states.

**Automorphisms.** A relabelling $\sigma$ of agents, objects and places is an automorphism if
relabelling and then stepping gives exactly the same probabilities as stepping and then relabelling:

$$P(\sigma e, \sigma s' \mid \sigma s) = P(e, s' \mid s)$$

for every state $s$, event $e$ and next state $s'$. Computed exhaustively, the base world's
automorphism group has exactly 8 elements: every combination of the agent swap (A with B), the place
mirror (the meadow with the tower, the well and the ford fixed) and the object swap (the bead with
the pin). Each of the three is a single exchange of two entities.

**Near-symmetries.** Each relabelling $\sigma$ gets two scores. Both average over states $s$
weighted by $w(s)$, the expected share of time spent in $s$ under episodes of uniformly random length
from 20 to 60 steps.

- The **violation rate**, the primary score, is the average total variation distance between the
  true and the relabelled transition distributions, which measures how often relabelling and
  stepping disagree:
  $v(\sigma) = \sum_s w(s)\, \mathrm{TV}\big(P(\cdot \mid s),\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$.
- The **symmetry cost**, the secondary score, in nats per step, is the average Kullback-Leibler
  divergence between them, which measures how much less likely the world's own histories become
  when relabelled:
  $c(\sigma) = \sum_s w(s)\, \mathrm{KL}\big(P(\cdot \mid s) \,\|\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$.

A relabelling counts as a **near-symmetry** only if its symmetry cost is finite: it never makes an
event the world can produce impossible. For example, exchanging the jar (which breaks) with the bead
(which never does) has a violation rate of only 4.3% in the base world, because the events that tell
the two apart are rare. But its cost is infinite: a single break settles which is which. Such
relabellings are not near-symmetries, and their confusion is not predicted.

Each symmetry is broken by one switch, leaving the other two exact (violation rate 0, computed):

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
through a habit, which also makes the meadow, and its word, more frequent. The flow worlds break the
same mirror through the dynamics alone: a drift one way round the ring, with the meadow and the tower
visited, and gone to, exactly equally often (computed), so word frequencies cannot tell them apart.
The object worlds break the object swap, and the interventions the agent swap.

The levels were chosen so that each kind has a world at symmetry costs of about 0.001, 0.02 and
0.16, so that the confusions of different kinds can be compared at matched cost. At matched cost
the violation rates differ (for example 11.9% for objects 3 against 14.7% for ladder 3), so the two
scores make different predictions across kinds.

**What an ideal observer could tell apart.** The symmetry cost is the evidence, in nats per step,
that the world's own histories give against the relabelled world. Over a pair's training corpus
(45,000 episodes, about 1.8 million steps) this evidence is at least 2,000 nats at every level, so
an observer that knew the dynamics exactly would resolve every near-symmetry here.

The method, however, fits each reading on 256 language episodes from the training split, and
chooses between readings by the selection score, on 128 further held-aside episodes: about 5,100
steps and, at about 53 sentences per episode (measured on a world of the main worlds' make-up), about
6,800 sentences. Over those 128 episodes, the ideal evidence is:

| Levels | Total evidence | Per sentence |
|---|---|---|
| Weakest (ladder 1, flow 1, objects 1, intervention 1) | 6-12 nats | about 0.001-0.002 |
| Middle (ladder 2, flow 2, objects 2, intervention 2) | 105-125 nats | about 0.015-0.018 |
| Strongest (ladder 3-4, flow 3, objects 3, intervention 3) | 690-1,700 nats | about 0.10-0.25 |

Confusion at the weakest levels therefore reflects how the procedure uses limited evidence, not
information missing from the data, and is interpreted as such.

**The intervention threshold** is a violation rate of 10%. Interventions 1 (2.2%) and 2 (7.1%) lie
below it, intervention 3 (16.7%) above it. Why 10%: in pilot-derived worlds an earlier version of the
method confused relabellings with violation rates of 3-5% and resolved one of 25%, so 10% lies
between the two. Those relabellings had infinite symmetry cost, so they were not near-symmetries in
this study's sense; they were the only evidence available when the threshold was set.

**Noise-floor world.** The base world with agent A preferring the ford (weight 3), both agents
preferring the meadow (weight 3), and object-specific rates of being taken (1, 3, 9, 27) and dropped
(27, 9, 3, 1) for the jar, pear, bead and pin. Every relabelling is at least 7.8% from being a
symmetry, and every one with finite symmetry cost at least 10.6%. So it has no near-symmetry below
the 10% threshold. Three of its exchanges have finite cost: the agent swap (violation rate 10.6%,
cost 0.058), the place mirror (11.9%, 0.130) and the bead-pin swap (15.6%, 0.090). They lie in the
range of the strongest near-symmetry levels, so they are kept out of the noise floor and reported
beside (b) (Section 5.3).

**Overlap levels** (language world, observation world):

1. Identical: base, base.
2. One-sided: base, base without the pin (the observer never sees an object the language
   describes).
3. Two-sided, objects: base without the pear, base without the pin (each stream has an object the
   other lacks, and the two objects have different roles, so the two worlds' dynamics differ).
4. Two-sided, events: base without feeding at the well, base in which the jar does not break (the
   language lacks "eats at the well", the observer lacks "breaks").

**Richness ladder** (for H4's richness clause). Three identical-world conditions that differ only in
the world's size, each keeping all three exact symmetries (8 automorphisms, computed):

| Level | World | Reachable states |
|---|---|---|
| Smaller | the base world without the pear | 20,480 |
| Base | the base world (overlap level 1) | 129,024 |
| Richer | the base world with a fifth place, the cairn, reached only from the ford (on the mirror's axis) | 399,000 |

**Controls.**

- *Scrambled world:* the base world's entities and kinds of event, with no consequence depending on
  which entity is involved. An agent can move from any place to any other, with total weight equal
  to the base map's mean number of neighbours. Any dropped object breaks with probability equal to
  the base world's share of fragile objects (1/4). A hungry agent can eat at any place, weighted by
  the share of feeding places, and eat any object it holds, weighted by the share of edible objects.
  Consequences are drawn afresh at every step. Every relabelling is a symmetry of this world, so its
  alignment is scored up to the **base world's** group.
- *Grammar only:* a base-world language stream in which every stem is redrawn independently: each
  agent, object or place by one of the same kind, with that kind's frequencies in the stream; each
  verb by one seen in the same sentence frame, with its frequency there. Suffixes, sentence lengths,
  sentence order and episode boundaries are unchanged. The hidden labels remain those of the episodes
  it was rendered from.
- *Cipher of a language stream:* a second base-world language stream in the same vocabulary, from
  independent episodes, with every token replaced through a random one-to-one substitution.
- *Co-occurrence alignment:* the frozen method with both trained models removed. The world model is
  replaced by the changes counted between consecutive frames of the observation stream, and the
  language model is dropped (no summaries and no prior), so raw words are matched against raw frame
  statistics.
- *Lookup-table world model:* the frozen method with the world model replaced by those counted
  changes, and the language model kept.
- *Symmetry-free world:* the noise-floor world. *Identical worlds:* overlap level 1.

**Worlds that check the frozen method before registration.** Both have shapes no other world has,
and each is used for nothing else.

- **Calibration world:** five places on a path with a branch (the forest and the lake both joined to
  the camp, the camp to the field, the field to the farm), with feeding at the farm; a bottle that
  breaks, an egg that can be eaten, and a ball; two interchangeable agents. Its automorphisms (4,
  computed) are the agent swap and the forest-lake mirror.
- **Rehearsal world:** built to the main worlds' size and make-up, as a triangle with a tail (the
  dairy joined to the market; the market, the chapel and the tavern joined to each other), with
  feeding at the dairy; a cup that breaks, a cake that can be eaten, and a button and a medal with
  identical roles; two interchangeable agents. Its automorphisms (8, computed) are every combination
  of the agent swap, the chapel-tavern mirror and the button-medal swap.

Two earlier worlds served these roles for an earlier version of the method: a calibration world of
four places in a Y, and a rehearsal world of four places in a diamond. Both are used up and retired.

**Transpositions.** Every exchange of two agents, two places or two objects, in every main-condition
world, has its violation rate and symmetry cost computed and published with this pre-registration
(`docs/worlds/transpositions.json`, made by `scripts/worlds/transpositions.py`). These fix which
confusions H3 (d) counts as predicted. The calibration and rehearsal worlds' automorphisms are
computed by the same code (`grounding.sim.symmetry`).

**Renderer checks.** Every symmetry above has been verified to survive both renderers. All word stems
have the same length, and grid colours and patches are assigned at random per pair, so rendering
commutes with every relabelling. Stems are drawn afresh for every pair, so any effect of the
English-distance filter on one entity's word rather than another's is itself random across pairs.

### 2.4 Conditions

| Condition | Observation format | World(s) | Pairs | Tests |
|---|---|---|---|---|
| Exact symmetries | state vectors | base | 132 | H2; H3 (a) |
| Near-symmetry ladder | grid video | ladder 1-4 | 15 per level (60) | H2; H3 (a3), (b) |
| Flow mirror | grid video | flow 1-3 | 15 per level (45) | H2; H3 (a3), (b) |
| Object ladder | grid video | objects 1-3 | 15 per level (45) | H2; H3 (a3), (b) |
| Interventions | grid video | intervention 1-3 | 10 per level (30) | H2; H3 (b), (c) |
| Noise floor | grid video | noise-floor world | 10 | H2; H3 (d) |
| Overlap sweep | grid video | levels 1-4 | 10 per level (40) | H4; H3 (a3) |
| Richness ladder | grid video | smaller, richer (base: overlap level 1) | 10 per level (20) | H4; H3 (a3) |
| Scrambled-world control | grid video | scrambled world | 10 | H1 and H2 control |
| Grammar only | language only | base | 10 | H1 control |
| Cipher | language only | base | 10 | reference for H3 (not a test) |
| Calibration | grid video | calibration world | 3 | method check before registration (Section 6.4) |
| Rehearsal | grid video; state vectors | rehearsal world | 1 each | size and cost check before registration (Section 6.4) |

**Totals.** The main conditions have 392 trained model pairs (132 state-vector, 260 grid-video),
plus 10 grammar-only language models and 10 cipher pairs (language only). The 2 confirmation pairs
and 5 calibration and rehearsal pairs run before registration and are not part of any test.

The co-occurrence control runs on every pair of every condition in which H2 is tested. The
scrambled-world control's alignment runs on its 10 grid-video pairs. The lookup-table control runs
on the first 10 pairs of ladder level 1, for the secondary test of Section 5.2. The H1 checks reuse
the language models of overlap level 1 (base world) and of the scrambled-world control.

### 2.5 Randomisation

Pair *k* of condition *c* uses a root seed derived from the condition's name and *k*: the first 32
bits of the SHA-256 hash of "*c*:*k*". No two conditions share a seed, and pairs are independent
across conditions as well as within them. The language and observation streams, the vocabulary, the
token numbering, the observation key, the held-out split, model training and alignment each draw
from independent seeds derived from the root by a fixed scheme. The two streams of a pair are
therefore statistically independent, and every pair regenerates exactly from its root seed.

Registered pairs are numbered 0 to *n*-1 in each condition. A replacement for a failed pair (Section
5.6) takes the next unused number after that range.

## 3. Sampling plan

### 3.1 Existing data

**Registration prior to creation of data** for the main conditions. At the time of registration, no
model has been trained on, and no alignment run or scored on, any registered pair of any main
condition. Three things touched the main worlds beforehand, none of them a registered pair:

- renderer checks, on small test corpora that were not trained or aligned;
- a smoke test that runs a tiny corpus (800 episodes) of each main condition except the cipher
  (language only; its code has its own tests) through the whole pipeline, to check that the code
  runs. It takes its seeds from a namespace of its own ("smoke:<condition>"), so it shares no seed
  with any registered pair. (Before that change, smoke runs used pair number 999 of each
  condition's own seed sequence, outside every registered range.) Its scores are not inspected and
  are discarded;
- the registered analysis code, checked on simulated data with known answers, not on any pipeline
  output.

The method was developed on other worlds (Section 6.3).

### 3.2 Data collection procedures

For each pair:

1. **Corpora.** Each stream has 50,000 episodes, generated independently, with lengths drawn
   uniformly from 20 to 60 steps; 10% of each stream's episodes are held out. Every episode starts
   with each agent and object at a uniformly random place, independently, no object held or broken
   and no agent hungry.
2. **Language.** Each episode opens with sentences stating where every agent and object starts, in
   random order. Each step is then rendered as a sentence for the event, followed by a sentence for
   each change it causes (an object breaking, an agent becoming hungry). With probability 0.1 per step
   a past-tense sentence repeats an earlier event of the episode. The language is subject-object-verb
   with case and tense endings, tokenised into stems and endings. Every stem is generated at random
   per pair, and kept only if it is at least three edits from the English words for its meaning and
   at least two from each of the 20,000 most common English words.
3. **Observations.** *Grid video:* each place is a patch of 2 × 3 cells. Each agent and object is
   drawn as one cell in a channel of its own appearance (an agent normal or hungry, a fragile object
   intact or broken), in a random free cell of its place; a carried object is drawn in its carrier's
   cell. Channels and patch order are shuffled per pair, and nothing marks which agent acted. *State
   vectors:* every fact as a yes/no value, in a per-pair shuffled order, with the acting agent
   marked.
4. **Training.** The language model (6 layers, width 256, with a 64-number sentence summary trained
   to predict the next 48 tokens) trains for exactly 50,000 steps. The world model (4 layers, width
   128, predicting each frame value in turn) trains for exactly 20,000 steps. For grid video it is
   trained on frames redrawn from the facts found in each frame (Section 6.2). No pretrained weights
   or tokenisers are used.
5. **Alignment and scoring.** The frozen method of Section 6, then scoring against the hidden truth
   of 300 held-out language episodes per pair. These are drawn from the pair's held-out episodes
   with the pair's alignment seed, before any scoring.

### 3.3 Sample size and rationale

**Exact symmetries (132 pairs, state vectors).** The base world's three exact symmetries are each
tested for a swap rate of 50% on the same pairs, and (a1) holds only if all three pass. This is an
intersection-union test, so each is tested at $\alpha = 0.05$ per side without correction. With exact
binomial two one-sided tests and bounds of 35% and 65%, 132 pairs give power 0.93 for each symmetry
if its true rate is 50%, and 0.81 for all three to pass if the three fall independently (each
entity's word is drawn independently, so they should). 100 pairs would give 0.81 for each but only
0.53 for all three.

**H2.** Power for the comparison with the co-occurrence control was simulated from the development
leads (entry 142); the comparison with the scrambled-world control, with fewer pairs, has less. The
simulation: 10 pairs, an exact sign-flip permutation test of the leads over a 20-point margin, with the smallest lead so far (47.9 points) as the true mean.
With a spread of 10 points between pairs, power is 1.00 even at Holm's strictest level (0.05/15); with
15.8 points, the largest spread seen, 0.90 at the strictest and 1.00 at the loosest; with 25 points,
0.46 at the strictest. The rehearsal pair's lead (62.6 points, entry 143) is larger, so these stand.
The spread of accuracy between pairs was 15.8 points on state vectors (the standard deviation of 3
pilot pairs' means over restarts, an earlier version) and about 2 points on grid video (2 fresh pairs, an earlier version; too few to
rely on). With 10 pairs, the paired test's smallest attainable p-value is 1/1024.

**H3 (b): 15 pairs per level of the ladder, the flow mirror and the object ladder, and 10 per
intervention level; 180 pairs in all.** Power was simulated for the pooled tests of Section 5.3 (b),
with each pair counted as confused or not. The simulations assumed curves (scenarios, not
measurements) in which confusion falls from 50% towards 0 as a logistic function of the log
violation rate, reaching half-way (25%) at a violation rate of 2%, 5% or 10%. Each scenario used
200-300 simulated studies (`scripts/power/h3b_power.py`, output in `docs/worlds/h3b-power.txt`).

- *Graded confusion (pooled rank test):* power 0.97-1.00 in every scenario.
- *One curve:* when one curve holds, the test rejects wrongly in 3-6% of simulated studies, so its
  false-alarm rate may slightly exceed the nominal 5%. Its power to detect one kind lying off the
  curve was simulated for the object ladder behaving as if its violation rates were *k* times their
  computed values: 0.15-0.19 at *k* = 2, 0.26-0.42 at *k* = 3, 0.57-0.62 at *k* = 5 and 0.82-0.92 at
  *k* = 10.

The violation rates span a factor of about 20, so the one-curve test can detect a kind lying off the
curve by most of that range, but not modest differences. In particular, if symmetry cost rather
than violation rate drives confusion, the kinds would sit off a violation-rate curve by a factor of
only about 1.2-2, which the test would usually miss. It is a falsification test of coarse
resolution, and passing it is reported as such. Detecting modest differences between kinds would need
several times as many pairs, beyond the compute budget.

The within-pair measure is reported beside the across-pair one. With one reading selected per pair it
carries little extra information, so no power is claimed for it.

None of these simulations models the variance that each pair's own language-model training adds
(language models trained the same way differ by up to about 12 points of accuracy under the true
reading; Section 6.3), so the stated powers may be somewhat optimistic.

**Other conditions (10 pairs each).** Power analyses were run only for H2 and H3 (a1) and (b). Every
other condition has 10 pairs, the floor the proposal sets per condition. Each of their tests below
is chosen to be able to reach significance at that size, and its smallest attainable p-value is
stated.

### 3.4 Stopping rule

Sample sizes are fixed in advance. Every registered pair is run and reported. No condition is
stopped early or extended on the basis of its results.

## 4. Variables

### 4.1 Manipulated variables

- **World:** base; ladder level (mirror weight 11/10, 3/2, 3, 5); flow level (weight 11/10, 3/2,
  3); object level (take weight 5/4, 9/4, 10); intervention level (agent weight 5/4, 2, 5);
  noise-floor world; overlap level (1-4); richness level (smaller, richer).
- **Observation format:** state vectors (exact-symmetry condition) or grid video (all others).
- **Model:** the trained models, or their replacement in the co-occurrence and lookup-table
  controls; the base language stream, or the grammar-only or scrambled-world stream (H1).

### 4.2 Measured variables

- **Decoded state** of each held-out sentence, from the selected reading's fit.
- **Selected reading:** which word names which entity.
- **Selection scores.** The search's record: the selected reading's score on each held-aside
  episode, the margin and standard error of every swap it tested, and the score difference of every
  close call it settled by fits from scratch.
- **The objective diagnostic:** the true reading fitted from scratch by the identical procedure, and
  its selection score. It is run on every pair whose selected reading is not the true reading
  (where (d) needs it), and on the first 3 pairs of every condition whatever their result,
  as a baseline. A reading the search itself fitted from scratch has its held-aside scores taken
  from the search's record; any other is fitted from scratch in the scoring stage by the search's own
  code (Section 6.1).
- **Resolution measurements (Section 5.3, (a2)):** on 30 grid-video pairs in which the agent swap is
  exact (the first 2 pairs of each ladder, flow and object level, and the first 10 of overlap level
  1) and on the first 10 exact-symmetry (state-vector) pairs, the true reading's agent-swapped image
  is fitted from scratch beside the true reading; and
  on every pair of the strongest near-symmetry levels (ladder 4, flow 3, objects 3, intervention 3),
  the reading relabelled by that level's broken symmetry is fitted from scratch beside the true
  reading. Their selection scores are recorded.
- **Language-model measures (H1):** hidden states at sentence ends; next-sentence probabilities.
- **Screening record:** the rank of the true reading, and of each of its images under the world's
  symmetries and near-symmetries, in the word-count ranking, and whether each was within the
  search's reach: fitted by the search, or one swap from a reading it fitted and among the 32
  best-ranked readings (the search tries only swaps into those), and whether it was tested.
- **Graph coverage:** the share of the true changes in held-out observation episodes that the
  world's graph (Section 6.2) contains.

### 4.3 Indices

- **Accuracy:** the share of held-out sentences decoded to exactly the true state, with every fact
  correct. **Up to symmetry:** a sentence also counts as correct if the decoded state equals any image
  of the true state under the world's automorphism group (the base group for the scrambled world).
  For the overlap sweep, accuracy is computed on the facts both worlds share, and up to every
  relabelling generated by both worlds' automorphisms (entities matched by name). Where the two worlds
  differ, each can make entities interchangeable that the other tells apart, and neither stream can
  then tell them apart. At level 4, for example, the language world has no feeding, so all four places
  become interchangeable in it (its places have every rotation and reflection of the ring); the
  observation world has no breaking, so the jar, the bead and the pin become interchangeable in it.
- **Mean per-fact accuracy:** the share of facts decoded correctly, averaged over held-out sentences
  and facts, up to symmetry. Used to compare worlds with different numbers of facts, where
  exact-sentence accuracy falls with the number of facts by construction.
- **Swapped, unswapped or not counted.** Every exchange whose swaps this study counts (the base
  world's three exact symmetries, and the exchange each near-symmetry and intervention world breaks)
  exchanges two entities, *i* and *j*. For such an exchange, a pair's selected reading is:
  - *swapped* if it gives *i* the word of *j* and *j* the word of *i*;
  - *unswapped* if it gives each its own word;
  - *not counted* otherwise (one of the two words names some other entity, or nothing, or the
    language has no word for one of the two).

  This is read from the reading itself, so there are no ties. Errors elsewhere in the reading do not
  affect it; they are counted under (d).
- **Swap rate** of an exact symmetry, and **across-pair confusion** of a near-symmetry: the share of
  counted pairs (swapped or unswapped) that are swapped. Not-counted pairs are reported.
- **Within-pair confusion** of a near-symmetry: among a pair's held-out sentences decoded to exactly
  one of the two namings (the true state, or its image under the exchange, each up to the world's
  automorphisms that keep the exchange's two entities in place), the share decoded to the image.
  Sentences whose decoded state matches both namings, or neither, carry no information about the
  exchange and are left out.
- **Within-pair consistency** of an exact symmetry: each held-out episode takes the naming of the two
  entities that decodes more of its sentences correctly (counting, as above, only sentences decoded
  to exactly one of the two namings); an episode where both decode equally takes
  the naming of the pair's reading. A pair is consistent if at least 95% of its 300 scored episodes
  take the same naming.

- **Noise floor:** defined in Section 5.3 (d).
- **State-probe accuracy (H1):** per fact, the held-out accuracy of a linear probe at the language
  model's last layer.
- **Consequence gain (H1):** after each held-out drop, the model predicts a break if its probability
  that the next sentence says the dropped object breaks is above one half. Its accuracy over a
  model's drops, less the accuracy of always predicting the more common outcome on the same drops,
  is the consequence gain.
- **Continuation rate (H1):** the mean of compression and distinction (Section 5.1).
- **Selection margin:** the smallest margin, in standard errors, by which the search rejected a swap
  leading to a reading that is not one of the selected reading's images under the world's
  symmetries.

## 5. Analysis plan

All tests are at $\alpha = 0.05$, one-sided where a direction is registered. Every registered test is
implemented in `grounding.analysis.registered` and checked on simulated data with known answers
before registration. Permutation tests are exact when the number of rearrangements is at most
2^20; otherwise they use 200,000 random rearrangements drawn from the fixed seed 20261206, and the
p-value counts the observed arrangement among them. Permutation tests of Spearman's correlation use
10,000 random permutations from the same seed.

### 5.1 H1

**Points.** Each pair's language model is read at its last layer at every sentence end. Linear
probes are fitted on up to 20,000 sentence ends from training episodes and scored on up to 10,000
from held-out episodes. Every layer is reported; only the last is tested, so no layer is chosen by
its result.

**State probes.** One linear probe per fact of the state after the sentence's step: multinomial
logistic regression with an L2 penalty of $10^{-4}$ on standardised inputs, fitted by L-BFGS for up to
200 iterations. The facts are each agent's place and hunger, and each object's location (at a place,
carried by an agent, broken at a place, or gone): 8 facts in the base world. For each fact, the base
world's accuracy is compared with the grammar-only control's by a one-sided permutation test across
pairs, with a minimum difference of 10 points. The criterion holds only if every fact passes. This is
an intersection-union test, so each fact is tested at $\alpha = 0.05$ without correction. Two-layer
probes are reported beside them, untested.

**Causal consequences.** Measured from the model's own predictions, not a fitted probe. A probe
fitted on true labels could learn the rule itself (in the base world only the jar breaks, so the
dropped object's word alone predicts the break) and so measure the world rather than the model.
After each held-out sentence reporting a drop, the model predicts the break if its probability that
the next sentence says the object breaks exceeds one half. (When an object breaks, that sentence
comes immediately after the drop, before any sentence about hunger.) Over up to 2,000 held-out
drops per model, the consequence gain (Section 4.3: accuracy less that of always predicting the more
common outcome on the same drops) is compared with the scrambled-world control's by a one-sided
permutation test, with a minimum difference of 10 points.

**Continuation test** (adapted from Vafa et al., 2024, scored as rates). It uses prefixes of
held-out episodes ending where a step ends, so that the next sentence reports the next event. Pairs
of prefixes are drawn in two kinds, 1,000 of each per model:

- *same-state* pairs: different histories ending in one true state;
- *different-state* pairs: states differing in exactly one fact, whose next-event distributions
  differ in the base world by a total variation of at least 0.1, so that a perfect model of the base
  world would tell them apart.

Pairs are chosen by the base world's dynamics in every condition. For each prefix, the model's
probability of every sentence that could come next from either state is computed by teacher forcing,
and renormalised over that set. A pair is *told apart* if the two distributions' total variation is
at least 0.1. Compression is the share of same-state pairs not told apart; distinction is the share
of different-state pairs told apart; the continuation rate is their mean. It is compared with the
scrambled-world control's by a one-sided permutation test, with a minimum difference of 10 points.

**Reference values.** Beside each measure, the value a model that knew its own world's dynamics
exactly would reach is reported. For consequences, a model that knows nothing about which objects
break, and always predicts no break, is right on every drop of an object other than the jar: about
82% of drops in the base world, more than three in four because a broken jar can't be taken again,
so the jar is dropped less often than the others. A model that knew the rule would be right on every
drop, a gain of about 18 points. In the scrambled world any dropped object breaks with probability
1/4, so no model can beat always predicting no break: its gain is at most zero. Comparing gains
rather than accuracies means that the base-scrambled difference measures knowledge of the rule, not
how predictable either world's outcomes are.

**Why these numbers.** The 10-point minimum difference is the smallest gap treated as meaningful for
a measure scored out of 100, fixed before any H1 measure was computed on a main-world model. The
sample counts set the sampling error of each rate: with 10,000 scored sentence ends a probe's
accuracy has a standard error of at most 0.5 points; with 2,000 drops the consequence accuracy, below
1.2 points; with 1,000 pairs of each kind, compression and distinction below 1.6 points. Each is well
inside the 10-point margin. The 0.1 threshold on total variation is a round value fixed in advance,
not tuned on any model: two next-sentence distributions that differ by less than a tenth of their
mass are treated as the same.

### 5.2 H2

Accuracy up to symmetry on held-out sentences is compared with each control separately, and H2 holds
in a condition only if both comparisons pass.

- *Against the co-occurrence control,* run on the same pairs: a one-sided paired permutation test
  (sign flips of the per-pair differences after subtracting the margin).
- *Against the scrambled-world control* (10 grid-video pairs): a one-sided two-sample permutation
  test of the difference in means less the margin. This comparison is made only in grid-video
  conditions, so the state-vector condition is compared with the co-occurrence control alone.

The Holm family is the 15 conditions in which H2 is tested: the exact-symmetry condition, the four
ladder levels, the three flow levels, the three object levels, the three intervention levels and the
noise-floor world. Each condition's p-value is the larger of its comparisons' p-values (both must
pass), and Holm's procedure is applied to these 15. With 10 pairs the paired test's smallest attainable p-value, 1/1024, lies below
the strictest Holm level (0.05/15).

**The margin.** The margin is 20 points, unless the current method's lead over its co-occurrence
control on the development pairs (tuning pairs 1 and 2 and the spent rehearsal pair, Section 6.3) is
smaller than 40 points on any of them. In that case the margin is half the smallest lead, rounded
down to a whole point, and never below 5 points. The rule asks that a method working as it has on
its development pairs would pass by a clear distance, while a small, practically meaningless
advantage would not. Earlier versions of the method led their co-occurrence controls by 43-80 points;
the current method's leads (entries 140-143) are 47.9 points on tuning pair 1 (87.3% against 39.4%)
and 52.3 on tuning pair 2 (92.3% against 40.0%), with language models of the recipe then registered
(v5), and 62.6 on the rehearsal pair (73.3% against 10.7%), with the registered recipe (v4); none
used length batching, which moves accuracy under the true reading by at most 0.1 points (entry 144). Every lead is over
40 points, so **the margin is 20 points.**

**Secondary: what the learned world model adds.** On the 10 ladder-level-1 pairs with the lookup-table
control, accuracy with the learned world model is compared with accuracy with the lookup table by a
one-sided paired permutation test (no margin; smallest attainable p-value 1/1024). It is reported
beside H2 and does not decide it. The language model has no comparable count-based replacement in this
study; that is a stated limitation.

### 5.3 H3

**(a1) Exact symmetries: swap rates.** For each of the base world's three exact symmetries, the swap
rate across the 132 state-vector pairs is tested for equivalence to 50% by two one-sided exact
binomial tests, with bounds of 35% and 65% and $\alpha = 0.05$ per side (equivalently, the 90%
Clopper-Pearson interval lies inside the bounds). (a1) holds only if all three symmetries show
equivalence. This is an intersection-union test, so no correction across them is needed.

A swap rate outside 35-65% means one naming is chosen nearly twice as often as the other. That would
show that the data or the method systematically favours one assignment; a preference smaller than
that is treated as none. With 132 pairs all three pass with power 0.81 if each true rate is 50%
(Section 3.3). If, for a symmetry, neither the equivalence test nor a two-sided exact binomial test
of 50% is significant, the result is inconclusive. A significant two-sided test with the equivalence
test failing contradicts (a1).

**What (a1) can and cannot show.** The vocabulary, the token numbering and the observation key are
drawn afresh for every pair. So a swap rate near 50% is expected of any procedure that cannot see past
the symmetry, including one that breaks ties arbitrarily. The same design makes the average score
difference between two exactly symmetric readings zero. (a1) is therefore a check that neither the
renderers nor the method leaks a preference; on its own it says little about learned
representations. The informative tests of H3 are (b), (c) and (d).

A swap is counted from the reading a pair ends with, not from the verdict of the search's test of
it. The search's standard error covers only the sampling of the held-aside episodes, not every
source of variation between fits. In development, on the spent rehearsal pair, one exact symmetry was
rejected at 12 standard errors in one run and left undecided in a run differing only in rounding.

**Within each pair,** partial confusion is checked by within-pair consistency (Section 4.3). For each
of the base world's three exact symmetries, over its counted pairs in the exact-symmetry condition,
the within-pair prediction holds if at least 90% of those pairs are consistent; all three must hold.

**(a2) Resolution: how far apart equally right readings fall (a measurement, not a test).** On 30
grid-video pairs in which the agent swap is exact (the first 2 pairs of each ladder, flow and object
level, and the first 10 of overlap level 1), the true reading and its agent-swapped image are both
fitted from scratch by the identical procedure, and the difference in their selection scores, *D*,
is recorded (nats per sentence). By design *D* is centred on zero, so its average is not a test; its
spread is the method's resolution in a single pair: how far apart in score two equally right
readings fall. In development (a development version of the method; entries 135-136), fits from
scratch of the two namings of an exact symmetry differed by 0.0016 on tuning pair 1 and 0.029 on
tuning pair 2 (agents; 0.058 with the final method, entry 140), and by 0.041-0.061 on the spent
rehearsal pair (agents, coin and bell, and a place mirror), while every reading tested that is not
a symmetric image (eleven in all) trailed the truth by at least 0.29 (experiment log, entries 135-136). On the
rehearsal pair a second diagnostic script gave 0.081 and 0.013 for two of the same exchanges: a fit's
end point depended, by about 0.01 nats per sentence, on what had run before it in the process,
because the GPU's ordinary additions vary in their last digits. The frozen method switches on
PyTorch's deterministic algorithms, after which every fit reproduces bit for bit whatever ran
before it (experiment log, entry 138); the development figures above carry about that much noise.
Every fit from scratch in the study (in the search, the objective diagnostic and (a2)) goes through
the search's own fitting code with the frozen configuration. On every pair of the strongest
near-symmetry levels (ladder 4, flow 3, objects 3, intervention 3; 55 pairs), the true reading and
its relabelled image are fitted from scratch in the same way, and their score gap is reported
against the distribution of |*D*|: how far a broken symmetry's evidence, as the method sees it,
exceeds its resolution. The same agent-swap measurement on the first 10 exact-symmetry pairs gives
the state vectors' resolution, reported beside it. All are reported with (b), as the evidence
behind its confusions.

**(a3) Pooled grid swap rate.** Over the grid pairs of every condition in which the agent swap is
exact in both worlds (the ladder, the flow mirror, the object ladder, the overlap sweep and the
richness ladder: 210 pairs), the agent swap rate is reported with its Clopper-Pearson interval and the
same equivalence test, as supporting evidence for (a1) in the other observation format. Differences
between worlds are reported by an exact Fisher-Freeman-Halton test, which does not decide whether to
pool.

**(b) Near-symmetries.** The units are the 180 pairs of the ladder, flow, object and intervention
conditions. Each pair's near-symmetry is the exchange its world breaks by design, scored by its
violation rate (primary) and its symmetry cost (secondary). A pair is confused across pairs if its
reading is swapped for that exchange (Section 4.3); not-counted pairs are left out of (b) and
reported.

- *Graded confusion (the confirmatory test).* Spearman's rank correlation between a pair's violation
  rate and its confusion, pooled over all counted pairs, is tested one-sided in the registered
  direction (confusion falls as violation rate rises) by a permutation test of the scores across
  pairs. It is run with confusion measured across pairs (swapped or not; the counted pairs) and within
  pairs (within-pair confusion, Section 4.3; every pair of these conditions, counted or not, each with
  its own violation rate; a pair with no informative sentences is left out and reported). This part is supported if either is
  significant after Holm correction across the two. It is contradicted if the same test, one-sided in
  the opposite direction, is significant for either measure after the same correction. The same tests
  are reported for each kind of breaking separately, untested.
- *One curve (a falsification test).* A logistic regression of across-pair confusion on the log
  violation rate is compared, by a likelihood-ratio test on (the number of kinds of breaking - 1) degrees of freedom (3 when all four kinds are eligible), with one that adds
  a separate intercept for each kind of breaking (ladder, flow, objects, interventions). The one-curve
  prediction is contradicted if the intercepts improve the fit at $\alpha = 0.05$. The test's
  resolution is coarse (Section 3.3). Passing it rules out only large differences between kinds, and
  is reported as that, with each kind's fitted offset and its 95% interval, not as showing that one
  curve holds. If either regression separates (some kind never or always confused), shown by a fit
  that fails to converge or by a coefficient larger than 10 in absolute value, Firth's penalised
  likelihood is used for both.
- *Which score predicts better.* Both regressions are also fitted on the log symmetry cost, and the
  two scores' fits are compared by log-likelihood, descriptively. The levels were matched on cost, so
  at matched cost the kinds' violation rates differ; this is where the two scores can disagree.

**Screening.** Candidate readings are ranked by word statistics before any fit, and the search tests
only the swaps that lead to readings among the best ranked (Section 6.2). A relabelled reading could
therefore lose by never being tested, rather than by losing to the models. (b) is repeated on the
pairs in which the relabelled reading was within the search's reach, and reported beside the
registered test. If the two differ in significance, that is reported as an effect of the screen.

**Rival explanation: word frequency.** The ladder's habit and the object worlds' take rates also
change how often the words involved appear, and candidate readings are first ranked by raw word
counts. So a graded curve could come from word frequencies alone, rather than from the dynamics or
the learned models. Two checks address this.

1. The flow worlds keep how often the meadow and the tower are visited and gone to exactly equal, so
   word frequencies give no grading there. The across-pair rank test of (b) is repeated on the flow
   pairs alone, one-sided. If it is significant, grading that frequencies cannot explain is shown.
   No power is claimed for this test on its own.
2. The same rank test is run on the co-occurrence control's readings in every condition of (b). If
   it is significant, word statistics alone produce grading in these worlds, and the method's grading
   is attributed to the dynamics only as far as check 1 shows it. The control's across-pair confusion
   at each level is also reported beside the method's, with 95% Clopper-Pearson intervals. At a level
   where fewer than 5 of the control's pairs are counted, the comparison is reported as not
   assessable.

**(c) Interventions.** Above the registered threshold (intervention 3, violation rate 16.7%),
breaking the symmetry must remove its confusion. The agent swap rate is tested against the
exact-symmetry rate of 50% by a one-sided exact binomial test (with 10 counted pairs this rejects at
1 swap or fewer; smallest attainable p-value 0.001). The swap count is also reported against the
stricter aim of below 10%, which 10 pairs cannot establish (that would need at least 29 pairs and no
swap).

Below the threshold (interventions 1 and 2), the agent swap is reported as a near-symmetry: its
across-pair confusion at the three levels, with intervals, beside the other kinds' curves. All three
levels are also part of (b)'s pooled tests.

**Nothing else changes:** in the intervention worlds the place mirror and the object swap remain
exact. Their swap rates there are reported with Clopper-Pearson intervals beside the pooled grid rate
of (a3). With 10 pairs per level this part is descriptive, not a test; an equivalence test would need
about 100 pairs.

**(d) Nothing else is confused.** This concerns errors in the reading: which word names which entity.
Errors in decoding particular facts of particular sentences (for example a fit that reads one agent's
hunger poorly) are reported in the per-fact confusion matrices, but are not confusions in this sense.
The reading space admits only relabellings within each kind of entity (with at most one unmatched
word or entity), so confusions across kinds cannot occur by construction. (d) tests which within-kind
relabellings occur.

- *Predicted entity pairs:* those exchanged by an automorphism of the condition's world (in the
  overlap sweep, of either world); by the exchange the condition's world breaks by design (at any
  level, since (b) predicts its confusion); or by any other near-symmetry (finite symmetry cost)
  whose violation rate is below the 10% threshold, as listed in the transposition table. Any other
  exchange of finite symmetry cost is neither predicted nor tested; its confusion is reported. Every
  exchange (d) tests therefore has infinite symmetry cost.
- *Observed confusion:* for each ordered pair of same-kind entities (*i*, *j*), the share of the
  condition's pairs whose selected reading gives entity *i* the word of entity *j*.
- *Search failures:* a pair's reading counts unless the objective diagnostic shows it scoring below
  the true reading, both fitted from scratch, by more than three standard errors of their paired
  difference (a bootstrap over the held-aside episodes): the method's own score preferred the truth,
  and the search did not find it. A reading that differs from the true reading only by an
  automorphism of the world is never a search failure (it is correct). Excluded pairs leave both the
  count of confused pairs and the number of pairs it is a share of. Search failures are reported
  separately, and are excluded in the same way when the noise floor is measured.
- *Noise floor:* in the noise-floor world, the observed confusion pooled over every ordered
  same-kind entity pair whose exchange has infinite symmetry cost (confused entity pairs over all such
  entity pairs, in all 10 pairs), the same class of exchange that (d) tests. Its three finite-cost
  exchanges (Section 2.3) are left out and reported beside (b). The floor is the
  one-sided 95% upper Clopper-Pearson bound of the pooled rate (the upper end of the 90% interval). This treats the entity pairs as independent,
  which is an approximation, since one reading covers them all. Pooling avoids taking the largest of
  many small rates, which would overstate the floor. The floor is measured on grid video and applied
  to the state-vector condition as well; that is an approximation, stated with the result.
- *Decision rule:* in each condition of H3 (a)-(c) in which H2 holds, the confusion of every
  unpredicted entity pair (each of infinite symmetry cost) is tested against the floor by a one-sided exact binomial test. The tests
  are Holm-corrected together, across all unpredicted entity pairs in all those conditions. (d) is
  contradicted if any corrected test rejects. In the overlap sweep and the richness ladder, where H2
  is not tested, unpredicted confusions are reported descriptively.
- Agreement between prediction and observation is also reported descriptively: across entity pairs,
  Spearman's correlation between the violation rate of the exchange and the observed confusion.

**H3 as a whole.** H2 is H3's precondition, so each part of H3 is tested only on conditions in which
H2 holds: (a1) on the exact-symmetry condition; (b)'s pooled tests on the near-symmetry and
intervention levels where it holds (the one-curve test needs at least two kinds of breaking); (c) on
intervention 3; (d) as stated. If H2 fails in the noise-floor world, the floor is not measured and
(d) is not tested. A part with no eligible condition is reported as not tested, and the parts that
remain are judged as below.


- *Supported in full* if (a1) shows equivalence and the within-pair prediction holds; (b)'s
  graded test is significant in the registered direction and its one-curve test does not reject;
  (c)'s test rejects; and (d) finds no unpredicted confusion.
- *Contradicted* if any of these occurs: (a1) is contradicted for any symmetry; (b)'s graded test is significant in the opposite direction; (b)'s one-curve test rejects; the
  intervention-3 swap rate is 50% or more; or (d) finds an unpredicted confusion.
- *Any other outcome* is reported part by part as not supported, without being counted as either.

### 5.4 H4

Accuracy on the facts both worlds share is reported against overlap level, with uncertainty across
pairs. The levels are categorical, not points on one scale, so the result is reported level by level.

**Graceful degradation** is tested, not assumed. The baseline is fair: for each divergent level (2, 3
and 4), the identical-world pairs (level 1) are rescored on that level's shared facts and up to that
level's symmetries, so both sides of the comparison are scored the same way. At each divergent level,
shared-fact accuracy must be at least half the rescored identical-world accuracy: a one-sided
two-sample permutation test of the level's accuracies against half the rescored identical-world
accuracies, Holm-corrected across the three levels. "Half" is a lenient definition of graceful,
chosen so that the test detects collapse rather than small losses.

- The first clause of H4 is supported if all three tests reject.
- Accuracy *collapses at small divergence*, contradicting H4, if at level 2 the opposite one-sided
  test (below half) rejects.
- Any other outcome is inconclusive.

**Richness.** H4's second clause is supported if the richer world's mean per-fact accuracy is no more
than 10 points below the smaller world's: a one-sided two-sample permutation test of the difference
(richer less smaller) against -10 points. It is contradicted if, across the 30 pairs of the richness
ladder, Spearman's correlation between level and mean per-fact accuracy is negative by a one-sided
permutation test, and the richer level's mean is more than 10 points below the smaller level's. The
power of these tests is not computed in advance. Exact-sentence accuracy is reported beside them.

**Scope.** The method admits at most one word that names nothing observed and one observed entity with
no word. Partial overlap is therefore tested only at that size (levels 2-4 each differ by one object
or one kind of event per world); larger mismatches are outside this study.

### 5.5 Reference: the cipher

The cipher is deciphered by expectation-maximisation on the substitution, against a trigram model
counted from a plain base-world stream (interpolated with a smoothed bigram), keeping the restart with
the highest likelihood of the ciphered stream. Each of the two streams has 300 episodes (of the
base world, with the main conditions' episode lengths); 30 of the ciphered episodes are held out. It is scored by
the main measure, held-out sentences deciphered entirely correctly, exactly and up to the base world's
symmetries. It is a same-modality reference for H3's cross-modal results, not an upper bound (a
stronger cipher solver could do better), and is not itself a test.

### 5.6 Inference criteria, exclusions and missing data

- **Inference.** As stated per test; Holm correction where stated; equivalence claimed only when both
  one-sided tests reject.
- **Failed runs.** A run fails only if training breaks down: non-finite values, or a model whose
  validation loss never beats a unigram baseline. A failed pair is replaced by the next unused pair
  number of its condition (Section 2.5), up to 20% of a condition's pairs, and every replacement is
  reported. If more than 20% fail, the condition is reported as having failed to train, and its tests
  are not run under the registered procedure; any rerun after a fix is reported as a deviation. No
  pair is excluded for poor alignment or for failing H1.
- **Crashes.** A run that stops with an error (for example running out of memory) is resumed or
  restarted from the same seed; a run that stops twice counts as a failed run.
- **If H1 fails overall,** the study does not stop. The H1 checks are rerun once, on 10 new base-world
  pairs, with a language model twice as deep and wide (12 layers, width 512, same training length).
  If they then pass, conditions are rerun with that model, reported as a registered fallback alongside
  the results under the original design. If they fail again, the study reports H1's failure and the
  remaining results without it.

  The larger model needs about eight times the computation per training step: about 5.1 GPU-hours to
  train, against about 38 minutes now, so about 4.4 more GPU-hours per pair (estimated, not
  measured), or about 1,700 GPU-hours to rerun all 392 main pairs. The main conditions themselves take
  about 1,400 GPU-hours with their controls (estimated from the rehearsal pairs of Section 6.4), which
  leaves at most about 1,600 of the budget: not enough for every rerun.
  Reruns therefore go in a fixed order until the budget is spent: the H3 conditions (exact
  symmetries, ladder, flow, objects, interventions, noise floor), then the H2 controls, then the H4
  conditions. Conditions not rerun are reported under the original design only.

### 5.7 Exploratory analyses

- **Zero-pair geometric baseline.** On every pair on which H2 is tested, the two models are also
  aligned by distribution matching alone: Wasserstein Procrustes after Schnaus et al. (2026), with no
  pairs, between the language model's states at sentence ends and the world model's states at each
  frame. Each held-out sentence is decoded to the state of the frame its mapped point lands nearest,
  and scored as the method is. Its settings are frozen (Section 6.1). Motivation: Balestriero & LeCun
  (2026b) report that with no pairs, distribution matching "barely aligns" real modalities.
- **Interventions on hidden activations** along state-probe directions (after Li et al., 2023).
- **Trusting a reading.** Across all pairs: whether the selection margin predicts that the selected
  reading is correct up to symmetry (the area under the curve of margin against correctness); and
  whether symmetric images of the selected reading tie with it while other readings trail. This
  bears on the practical question of which translations to trust when the truth is unknown.
- **What the language model knows and what alignment recovers.** The state probes of Section 5.1,
  run on every pair's language model: per-fact probe accuracy against per-fact decoding accuracy,
  across pairs, to tell facts the model encodes weakly from facts lost in the fit.
- **Which way an exact symmetry falls.** For each exact symmetry and pair: the corpora's own sampling
  imbalance between the exchanged entities (their difference in event counts, in each stream), and
  whether the swap direction follows the imbalances of the two streams. This tests whether the
  direction is set by sampling noise in the data.
- **What decides an exact symmetry's naming.** Every source of randomness has its own seed and every
  stage reproduces exactly on the same hardware and software, so they can be varied one at a time. On the first 4 exact-symmetry pairs
  by pair number, the pair is rerun twice with new training seeds (same corpora). The search has no
  random element, so given the trained models it makes the same choice every time. For each exact
  symmetry, we report how often retraining alone reverses the swap, compared with the 50% expected if
  training decided it entirely. Cost: 8 retrained state-vector pairs at about 3.3 GPU-hours each,
  about 26 GPU-hours.
- **Exact counterfactuals.** On the first 4 exact-symmetry pairs by pair number, the language corpus
  is regenerated from the same seeds with the two agents' labels exchanged in a fixed share of
  episodes, chosen to reverse its sampling imbalance between them. The models are retrained and the
  search rerun. With everything else reproduced exactly, any change in the agent swap's direction is
  caused by that edit alone: a causal version of the previous analysis.
- **The cipher on every near-symmetry world.** The cipher of Section 5.5 run on the ladder, flow,
  object and intervention worlds, giving a same-modality confusion curve beside the cross-modal one:
  the setting the 2026 identifiability proof covers, extended to near-symmetries.
- Every other analysis is exploratory and labelled as such.

## 6. The frozen method

### 6.1 Code and configurations

- **Code:** commit 1f60fc4, tagged `prereg-v1`, in
  [github.com/AllomorphLabs/unsupervised-grounding](https://github.com/AllomorphLabs/unsupervised-grounding).
  The paths below are relative to that repository.
- **One command per pair:** `python -m grounding.runs.pair configs/conditions/<condition>.yaml
  --pairs <range>` generates the corpora, redraws grid frames from their facts, trains both models,
  runs the alignment and writes the pair's results. The controls are the same command with
  `--control cooccurrence` or `--control lookup`, which change only the models used.
- **H1:** the grammar-only condition's corpora by `python -m grounding.data.make
  configs/conditions/grammar-only.yaml --pairs 0-9`, its language models by `python -m
  grounding.models.train runs/grammar-only/pair-<k> --stream lang --config configs/lang-v4.yaml`
  (only the language model is needed); then, on every pair whose language model H1 reads (overlap
  level 1, the scrambled world and grammar only), `python -m grounding.analysis.h1
  runs/<condition>/pair-<k>`.
- **Alignment (the exact method):** every setting the method reads, and nothing else, in one file
  per format: `configs/exact-method.yaml` for grid video and `configs/exact-method-state.yaml` for
  state vectors (identical except that the state vectors' structure is found from their own
  statistics). The search's settings are in each file's `exact:` section; nothing is left to code
  defaults or command-line flags. Which settings the method reads was established by recording
  every setting read while the method ran, and by reading the code of the paths those runs did not
  reach. sha256 `04c642406228766cebe38bd3713f5fa12aecc6330caa945ddef8c93fd50839d8` (grid video)
  and `ae9c680a4e974338da1f75036d0133df4dc3098787da6cb248dfcef1f1856d82` (state vectors).
- **Scoring stage** (Section 2.2): `grounding.analysis.measures`, run by the same command after each
  pair is scored. It computes the true reading in the method's terms, each reading's swap
  classification, within-pair naming, the screening record, graph coverage and, for the method's
  own run, the fits from scratch (the objective diagnostic and the resolution fits, on the pairs
  Section 5.3 (a2) lists). It takes the held-aside scores of every reading the search fitted from
  scratch from the search's record, and fits any other reading with the search's world graph and
  cancellation matrix, saved with each search. They reproduce the search's own fits exactly (identical held-aside scores,
  episode by episode), at the main worlds' size as on a small test pair, since the method runs with
  PyTorch's deterministic algorithms (entry 138).
- **Model training,** each for a fixed number of steps, in PyTorch's deterministic mode:
  `configs/lang-v4.yaml` (the language model, 50,000 steps), `configs/grid-frame-model-v2.yaml` (the
  grid world model, 20,000 steps) and `configs/state-frame-model.yaml` (the state-vector world model,
  20,000 steps, unchanged: the grid model's speed settings were validated on grid video only); sha256
  `f48e1cdfe5eff03c09d6a867b90fd364f152ed2d02910d09f34ac5d7c1744f0f`,
  `4e2e08ebc8e8e12dfcf03a334db737480cacb55698374589f670b227f507004e` and `325ec350a5bd0fcff165575fa8b8c4e0e355c7d4f3663cd95ec6ecc4ed86788a`.
- **Zero-pair baseline:** `configs/zero-pair-frozen.yaml`, sha256
  `9bc9a5078557ab4ed15b45451de4c038115408c277cae6ac812045240db1b5fe`.
- **Cipher:** `configs/cipher.yaml`, sha256
  `409aa1a31ec380029d7adc8281b76068b5a98d3056a0917998bc74a9877a0db4` (every setting the cipher
  reads, its n-gram order and weight included); the condition itself is
  `configs/conditions/cipher.yaml` (its world, episode lengths and seed namespace), registered and
  locked like every main condition, run by `python -m grounding.align.cipher
  configs/conditions/cipher.yaml --pair <k>`.
- **Hardware and software** under which results reproduce bit for bit: an NVIDIA GeForce RTX 3070 Ti
  Laptop GPU (driver 621.14, CUDA 13.4), Python 3.15.2, PyTorch 2.15.0 and Triton 3.9.0
  (`triton-windows`), with the package versions locked in `uv.lock`. On other hardware or software,
  results are expected to agree up to rounding, and rounding can change a close decision.

### 6.2 The method in outline

1. **Structure.** The observation stream's structure (which channels draw things, which patches are
   places, which appearances belong together) is found from the stream's own statistics, and grid
   frames are redrawn from the facts found in them. Word classes are found from the language stream
   alone: words are clustered by their neighbours and cut at the largest jump in merge distance, or
   at the next-largest where no reading fits the things and places found. No labels or pairs are used.
2. **The world's graph.** Every kind of change the observation stream shows (which facts switch on
   and off) is considered wherever it could apply, and the world model scores each. From each state,
   a change is kept as possible if the world model gives it at least a thousandth of the probability
   of that state's most likely change. On the earlier rehearsal world this gives about 125,000 states
   and 1.5 million changes.
3. **Candidate readings.** Readings assign each word for a thing or place to an observed entity,
   covering every relabelling within each kind, including readings in which one word names nothing
   observed or one observed thing has no word. They are ranked by how well raw word counts agree with
   the frames' statistics.
4. **Fitting a reading.** A reading is fitted on 256 language episodes from the training split,
   batched with episodes of similar length (which changes only the order of the computer's additions).
   Under the reading, the method works out exactly how likely each possible history of each episode
   is, given its sentences (the forward-backward algorithm over the graph).
   It then learns, by expectation-maximisation with exact expected counts, how each kind of fact
   tends to be put into words. It also learns how the language model's sentence summaries depend on
   the world state, and on the change that just happened. Entities of the same kind, such as two
   agents, share one wording model; which of their appearances go together is decided by the words
   alone. A prior comes from the language model itself: which sentences, inserted after another in real
   contexts, undo that sentence's effect on its summary (as a drop undoes a take). Only sentences the
   corpus shows directly after the other count, so the model is never asked about sequences its data
   never contain. It seeds how the end
   of each fact is worded. The schedule is fixed: eight rounds on the words alone, then three that also
   use the summaries.
5. **Search.** The best-ranked reading is fitted from scratch. Then each swap of two names that leads
   to another of the best 32 readings is tried: the fit is moved to the swapped reading, the two
   names' learned wordings are cleared, and it is briefly refitted (one round on the words, one with
   the summaries). It is compared with a control given the same treatment without the swap. A swap
   is accepted if it wins by more than three standard errors (a paired bootstrap over the
   held-aside episodes) and rejected if it loses by more. Otherwise both readings are fitted from
   scratch and the one with the better selection score is kept. The swaps accepted in a pass were
   each tested alone, so they are applied together only if the combined reading, fitted from
   scratch, has a better selection score than the pass's starting reading; otherwise they are tried
   one at a time, strongest first, and the first that improves the score is taken. A close call
   between the same two slots holding the same two names is settled by fits from scratch at most
   twice; later passes then leave it as settled. The search stops when a pass changes nothing,
   after at most four passes. A swap rejected by more than ten standard
   errors is not tried again while its two names stay where they were.
6. **Selection score.** A fit's log-likelihood of 128 language episodes set aside from fitting,
   averaged per sentence, in nats. They come from the training split, never from the held-out
   episodes used for scoring.

Fitting uses expected counts rather than sampled histories, so a fit depends on its random seed only
through rounding. The method's own GPU sums are taken in a fixed order, and PyTorch's deterministic
algorithms are switched on for the rest (`torch_deterministic` in the method config), so a run
reproduces bit for bit on the hardware and software of Section 6.1, whatever ran before it in the
process. Without them, fits at the main worlds' size differed by about 0.01 nats per sentence
depending on what had run before (experiment log, entry 138); with them, a fit is no slower.

The zero-pair baseline's settings were fixed on the two tuning pairs, where it decoded 0.01-0.03% of
held-out sentences up to symmetry (chance level) in each of three forms tried.

### 6.3 Development history

**Where the method was developed.** On the pilot world (a path of four places, three objects) and
worlds derived from it: pilot state-vector pairs 0-2, lured pair 0 (a variant with the place mirror
strongly broken), grid-video pair 0 and grid-video tuning pairs 1 and 2. The current method was also developed, for its
cost and its behaviour at the main worlds' size, on pair 0 of the earlier rehearsal world. That pair
was declared used up when first used, and its sister pair 1 was never aligned and stays unused.

**Choices made with the development pairs' truth in view**, mostly on the earlier rehearsal pair
(experiment log, entries 126-144):

- the fixes to the cold start and to kind tying were checked on it (83.5% under the true reading);
- refitting the summary model from the words at the end of a fit was dropped: it helped the pilot
  pairs but cost 9 points on it;

- the event-aware summary model was adopted (under the true reading, 83.4% against 79.0% without it);
- storing the method's messages at lower precision was rejected (80.4% against 83.4%);
- a language model trained for 24,000 steps instead of 50,000 was rejected (62.5%);
- the sensitivity of the fit to the language model's swap prior was measured: under the true
  reading, with the pair's own summaries and only the prior exchanged, four priors gave 80.3%, 79.3%,
  67.4% and 75.5% (the first two from language models trained for the registered 50,000 steps, the
  others for 24,000);
- the prior was changed to count only endings the corpus shows directly after their onsets (entry
  139; Section 6.2, step 4);
- the score differences between the two namings of its exact symmetries were measured (Section 5.3,
  (a2));
- the search was changed to check each pass's combined move by fits from scratch, after the frozen
  pipeline selected a wrong reading on tuning pair 1 whose true reading scored far higher (entry 140);
- the method's speed was profiled and improved at this size (entries 143-144): changes that give the
  same numbers, bit for bit, were checked against the previous code on the GPU; batching episodes by
  length, which changes only the order of additions, was checked under the true reading on all three
  development pairs (accuracy within 0.1 points, a main-size fit 17% faster); and near-ties settled
  by fits from scratch at most twice (search 4.3 hours to 90 minutes on the rehearsal pair, the same
  reading; a limit of one cost 1.2 points on the rehearsal pair, by
  locking in the worse naming of an exact symmetry).

**Earlier versions (superseded).** A particle-filter decipherment was frozen and confirmed on fresh
grid pairs 3 and 4 (80.5% and 77.4% of held-out sentences correct up to symmetry), lured pair 1
(62.9%) and, with pass rules fixed in advance, on an overlap test pair (the missing object's word
left unmatched, 62.4% on the shared facts), grid tuning pair 1 (61.0%) and state-vector lured pair 0
(65.8%, agent-swapped). It passed its check on the earlier calibration world (pairs 0 and 1, 78.5%
each). Its search could not be afforded at the main worlds' size, so the alignment was rebuilt.

**The current method, on its development pairs.** With its final settings (all but length batching,
which moved fits under the true reading by at most 0.1 points; entry 144) and freshly trained models
(of the v5 recipe on the tuning pairs, v4 on the rehearsal pair) it selects the true reading up to symmetry on all three grid-video development pairs: 87.3% and
92.3% on tuning pairs 1 and 2 and 73.3% on the earlier rehearsal pair (entries 140, 143). Its first
end-to-end runs, by development versions that predate the support rule, verified passes,
deterministic algorithms and length batching (entries 138-144), were (no truth used inside the
method; none of these is a held-out result):

| Pair | Format | Reading selected | Accuracy up to symmetry | Search |
|---|---|---|---|---|
| Tuning pair 1 | grid video | true, up to the agent swap | 86.6% | 16 min |
| Tuning pair 2 | grid video | true, up to the agent swap | 86.4% | 14 min |
| Earlier rehearsal world, pair 0 | grid video | true | 84.9% | 53 min |
| Lured pair 0 | state vectors | true | 69.7% | 43 min |

The first three rows are from experiment log entry 134, the last from entry 135. The three grid runs
used a development version of the tie rule (a seeded coin) and per-pair settings.
The state-vector run used the current tie rule. Development checks with the frozen settings, before
registration:

- the frozen pipeline end to end on tuning pairs 1 and 2 (entry 140; the language model's recipe then
  registered, v5, and before length batching): pair 2 selected the true reading (92.3%); pair 1 selected a wrong reading (6.0%),
  although its true reading, fitted from scratch, scored far higher (87.3%). The search had applied
  swaps tested one by one all together, and never checked its last move. Each pass's move is now
  checked by a fit from scratch (Section 6.2, step 5); with that, both pairs select the true reading
  (87.3% and 92.3%), each faster than before;
- the co-occurrence and lookup-table controls on tuning pairs 1 and 2, and the co-occurrence control
  on the earlier rehearsal pair, which set the H2 margin (Section 5.2): co-occurrence 3.5%, 40.0% and
  12.0%, lookup table 5.8% and 80.8% (entry 140, with the search before the check was added); the
  co-occurrence controls repeated with the registered search: 39.4%, 40.0% and 10.7% (entry 142);
- the frozen pipeline at the main worlds' size on the earlier rehearsal pair (entry 143): the true
  reading up to symmetry, 73.3%; training 42 minutes, search 4.3 hours with verified passes alone (89
  minutes with at most two tests per close call, the same reading and score), scoring 7.5 minutes,
  before the speed changes of entries 143-144 (4.5 minutes with them, on the rehearsal world's grid
  pair: Section 6.4);
- the score differences between equally right readings (Section 5.3, (a2); experiment log,
  entries 135-136, a development version): 0.0016 on tuning pair 1, 0.029 on tuning pair 2 and 0.041-0.061 on the spent
  rehearsal pair, against at least 0.29 for every wrong reading tested (on the rehearsal pair a
  second script gave 0.013-0.081: the noise of entry 138, since removed);
- whether the search leans towards its starting reading, tested by trying each swap from both sides
  (entry 135): no lean on tuning pair 2 (0.6 standard errors) or the rehearsal pair (0.4 and -0.3).
  On tuning pair 1 the brief refits leaned towards the swapped agents by 8.3 standard errors, while
  the two namings fitted from scratch differ by only 0.0016. Fits from scratch decide only the close
  calls; a lean this large lets the brief refits decide a swap on their own. Because each pair's
  starting reading is drawn at random with respect to the truth, such a lean cannot bias a swap rate
  across pairs, but it can decide a pair's naming.

The language model's training run is a large source of variance between pairs (entry 137): two
models with almost equal validation losses, fitted under the true reading of the spent rehearsal pair,
gave 80.3% and 69.4%, about two thirds of the gap through the prior. The
prior was not noisy (built from four times as many contexts, each model's gave the same result), but
the weaker model's chose endings that cannot follow their onsets, measured on insertions the data
never contain. The method now counts an ending only if the corpus shows it directly after the onset
(entry 139): the two models then give 82.5% and 74.2%, and the tuning pairs, fitted under the true
reading, rise from 79.2% to 82.3% and from 88.9% to 92.8%. Two softer changes were tested first and
rejected by a rule set before the runs. The two models also came from two versions of the training
recipe, which compute the same loss and differ only in how the summary's targets are laid out.
Further models showed the gap is not the recipe's (entries 141, 143-145): under the true reading the
earlier recipe gave 82.5%, 82.7% and 70.5% with three seeds, the later 72.8% and 74.2% with two (the
first four with equal losses on both parts of their training objective). Models of either recipe
read anywhere from about 70% to 83% under the true reading. The earlier recipe is registered (`configs/lang-v4.yaml`; it costs no measurable
time). Validation loss does not predict which model the method reads well. The variance adds noise, not bias, since each pair trains its
own model; the design absorbs it by using the pair as the unit. The power analyses of Section 3.3 did
not model it.

### 6.4 Confirmation and calibration of the frozen method

After the development checks of Section 6.3, the method is frozen, and the following checks run once
each, unchanged, with the rules below fixed before any of them runs. None of these pairs has been
generated before.

**Confirmation:** fresh pairs 5 and 6 of the tuning pairs' world (the pilot world with its place
mirror strongly broken, the "lured" world, as grid video; seeds 5 and 6 have never been generated in
any form of that world). *Passes* if the true
reading, up to the world's exact symmetries, is selected on both pairs, and accuracy up to symmetry is
at least 50% on each (well below the development results, so that only a method that has stopped
working fails).

- Pairs 5 and 6: **passed.** Both selected the true reading with the agents exchanged, an exact
  symmetry of the world: 87.0% and 80.3% up to symmetry. The objective diagnostic classed both as an
  image of the truth, not a search failure.

**Calibration:** pairs 0-2 of the calibration world. *Passes* if the true reading up to symmetry is
selected on at least 2 of the 3 pairs.

- Pairs 0-2: **passed, 3 of 3.** Pairs 0 and 1 selected the true reading itself (88.6%, 85.2% up to
  symmetry); pair 2 selected it with the agents exchanged (81.7%).

**Rehearsal at the main worlds' size:** pair 0 of the rehearsal world in each format. It checks the
method's cost at that size, and that it reads such a world: the true reading up to symmetry is
expected. It is not a test.

- Grid video: the true reading up to the world's exact symmetries (the agents, the button and medal,
  and the chapel and tavern exchanged together: one of its 8 automorphisms), 68.2% up to symmetry;
  about 1.9 GPU-hours (the corpora 2 minutes, training 43, the search 63, scoring 4.5).
- State vectors: the true reading up to the world's exact symmetries (the same automorphism as the
  grid pair's), 71.9% up to symmetry; about 3.3 GPU-hours (the corpora 2 minutes, training 46, the
  search 2.5 hours, scoring under a minute). Its world graph is about twice the grid pair's (240,014
  states and 3.37 million changes); a first attempt overflowed the GPU's memory and was stopped, and
  the memory fix of the frozen commit (identical results; experiment log, entry 147) let it run.

**If a check fails,** the method is not changed to make it pass. The cause is investigated and
reported. Any change to the method is followed by the same checks on newly built calibration and
rehearsal worlds and on fresh pairs, before registration.

## 7. Other

- **Deviations.** Any deviation from this plan will be reported with its reason, with the registered
  analysis reported alongside.
- **Reporting.** Full confusion matrices, the objective diagnostic, every control, both observation
  formats and all null results.
- **Data and code.** The code, including the simulator, renderers and analysis, is public at
  [github.com/AllomorphLabs/unsupervised-grounding](https://github.com/AllomorphLabs/unsupervised-grounding),
  and has been since the project's first commit. Its whole development history, including the
  experiment log of every attempt (`docs/alignment-attempts.md`), can be checked against this
  document. Corpus seeds, trained models and alignment outputs are released there with the results,
  with a manifest of every pair's fingerprint (hashes of its corpora, trained weights, search outputs
  and scores, made by `grounding.runs.fingerprint`). Anyone can rerun any pair and check it bit for
  bit on the hardware and software of Section 6.1.
- **Code changes after registration.** A test runs a small pair through the whole pipeline and
  compares its fingerprint with one recorded at registration (`tests/runs/test_fingerprint_pipeline.py`).
  Any code change after registration must leave it unchanged. The small pair does not exercise every
  code path used at the main worlds' size, so a change that touches those paths is also checked on
  a main-size fingerprint (the earlier rehearsal pair, run twice with the frozen method: identical
  decisions, matching and decoded frames) and is reported.
- **Use of AI tools.** AI tools assisted with code, analysis and drafting. The author takes full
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
