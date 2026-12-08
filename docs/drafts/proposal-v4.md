# Predicting the Limits of Unsupervised Grounding

**Shane Armstrong**, Allomorph Labs

Research proposal · Version 4 (draft) · 8 December 2026

*Draft. When accepted it replaces version 3 of 2 December 2026 ([`docs/proposal.md`](../proposal.md)),
and the Word version on the website must be updated to match. The confirmatory tests are fixed in
the accompanying pre-registration ([draft](preregistration-v2.md)). Items marked [TBD] are
measurements or decisions still to be made before registration.*

## Lay summary

When a machine works out what an unknown language means without a dictionary, some mistakes are
unavoidable. If two things in the world behave in exactly the same way, nothing in the data says
which word names which, and the best any method can do is guess. This project predicts, before the
experiment runs, which mistakes should be unavoidable, and then checks whether they are.

We build a small simulated world with agents, objects and places, and generate two kinds of data
about it that never overlap: descriptions in an invented language, and silent pixel-grid recordings.
One model learns from each. We then decode the language using only what the recording model knows,
with no translated examples, and score every answer against the simulator's ground truth.

In pilot work, earlier versions of the decoder recovered 63-81% of new sentences exactly (counting
interchangeable entities as alike), on data held back from their development. The current version was rebuilt so it can handle worlds of the
size the main experiment uses. With its final settings and freshly trained models, on the grid-video data it was
developed on, it recovers 87-92% in the small pilot-derived worlds and 73% in a world of the main
experiment's size, counted the same way. It has not yet been tested on data held back from its
development; that test comes before the study is registered.

The question now is threefold. Are the decoder's remaining errors the ones the world's symmetries
force? Are things that are only nearly interchangeable confused more often the more nearly
interchangeable they are? And how does decoding degrade when the two data sources describe partly
different worlds? In a small, fully controlled setting, the answers are a data point on an old
question, how much of meaning can be recovered from patterns alone. They also bear on a practical
one: which translations to trust when decoding a communication system nobody has a dictionary for.

## Abstract

We test whether the errors of unsupervised grounding can be predicted in advance from the
symmetries of the world being described. A simulated world produces two independent data streams:
descriptions in an invented language, and non-linguistic observations rendered as grid videos. A
next-token language model is trained on the first and a next-frame world model on the second, each
from scratch and from different episodes. The two are then aligned with no paired data, by
decipherment: the language is read as a code for world histories that the world model allows. Every
resulting reading (which word names which entity) is scored against the simulator's ground truth.

Structure can identify meaning only up to the world's automorphisms: the relabellings of entities
that leave every rule unchanged. This limit has recently been proven for two models of the same data
(Syrota et al., 2026) and shown on static stimuli (Xu & Kanan, 2026). For joint-embedding models of
different modalities, representations are identified up to a rotation (Balestriero & LeCun, 2026).
Our setting lies outside these results. Our models are next-step predictors of two modalities that
share a world but no data, and the symmetries are discrete automorphisms of the world's dynamics.

Because the world is built, its symmetries and near-symmetries are computed before any model is
trained, and the errors they imply are pre-registered. We test three predictions:

1. errors above a measured noise floor fall exactly on the predicted symmetries;
2. near-symmetries are confused more often the more nearly they hold, along one curve whatever kind
   of entity they exchange and however they are broken;
3. each confusion disappears when its symmetry is broken beyond a registered amount.

Every near-symmetry in these worlds could in principle be resolved from the full training data. Their
confusion therefore measures how the procedure weighs limited evidence, not information missing
from the world. We also measure how alignment degrades when each stream describes things the other
lacks, a case left open by the theory of unsupervised translation (Goldwasser et al., 2023).

Pilot work suggests the approach is feasible. On fresh pairs of models, earlier frozen versions of
the method decoded 63-70% of held-out sentences into exactly the right world state, up to the world's
symmetries, from state-vector observations, and 77-81% from grid video; without the trained models
they decoded under 1%. The current method, rebuilt to infer exactly over the world's possible
histories, has so far been run only on the data it was developed on: 73-92% on grid video with its
final settings, against 11-40% for the same method on raw word and frame statistics alone. Its check
on newly built worlds precedes registration.

**Keywords:** unsupervised grounding, identifiability, symmetry, decipherment, world models,
representational convergence, pre-registration

## Key terms

These are explained again where they are first used.

- **Reading:** an assignment of each word for an agent, object or place to an entity of the
  observation stream. Decoding a sentence uses a reading.
- **Automorphism (exact symmetry):** a relabelling of agents, objects and places that leaves the
  world's rules, including every probability, exactly unchanged. Example: two agents that obey
  identical rules can be swapped.
- **Near-symmetry:** a relabelling that almost leaves the rules unchanged, and never makes a
  possible event impossible.
- **Violation rate:** how often relabelling and stepping the world disagree, averaged over the
  states the world visits. Zero for an exact symmetry. The main score of a near-symmetry.
- **Symmetry cost:** how much less likely the world's own histories become when relabelled. A
  second score of a near-symmetry.
- **Pair:** one independently drawn pair of data streams, the two models trained on them, and the
  alignment of those models. The pair is the unit of analysis.
- **Swap rate:** for an exact symmetry, the share of pairs whose reading has the two
  interchangeable entities swapped.
- **Noise floor:** how often entities are confused in a world built to have no symmetries.
- **Selection score:** how well a fitted reading predicts a set of language episodes held aside
  from fitting, in nats per sentence (higher is better).

## 1. Introduction

Language models trained only to predict the next token show abilities that look like
understanding. Whether such models acquire meaning, and if so how much of it, remains contested.
One view holds that a system trained on linguistic form alone cannot learn meaning, because meaning
is the relation between form and something outside language (Bender & Koller, 2020). Another holds
that models trained on different data converge on a shared model of the world behind the data, so
that meaning learned from text could be matched to meaning learned from perception (Huh et al.,
2024).

These positions are hard to separate with natural data. In text and images we never know the true
referents of words, the symmetries of the world described, or how far two modalities overlap. This
project builds a world in which all three are known. It asks whether a model trained only on the
form of an invented language can be matched, without supervision, to a model trained only on silent
observations of the same world, and which parts of the meaning such a match can never fix.

The second part of the question has a precise answer in principle. Structure determines its
referents only up to isomorphism (Newman, 1928): any relabelling that preserves every relation fits
the data equally well. For two models of the same data this limit is now a theorem (Syrota et al.,
2026). We test whether it carries over to two modalities that share a world but no data. We also
predict, quantitatively, what happens for symmetries that only nearly hold, and measure what happens
when the two worlds only partly overlap.

## 2. Background

### 2.1 World models in sequence models

Predicting text well may require modelling the process that generated it. A transformer trained
only on Othello move sequences developed an internal board representation, which nonlinear probes
could read and which could be edited to change its predictions (Li et al., 2023). Related work finds
entity states in language models (Li, Nye & Andreas, 2021) and program semantics in models of code
(Jin & Rinard, 2024).

Probes can mislead in both directions. A powerful probe can find structure the model does not use,
and a linear probe can miss a world model stored in a different frame of reference (Nanda, Lee &
Wattenberg, 2023). A model can also pass probe tests while holding an incoherent world model;
sequence-level tests based on the Myhill-Nerode theorem detect this (Vafa et al., 2024).

### 2.2 Representational convergence

The Platonic Representation Hypothesis (Huh et al., 2024) proposes that models trained on different
data and modalities converge on a shared statistical model of reality. Unpaired translation between
text-embedding spaces (Jha et al., 2025), and matching of vision and language embeddings with few or
no pairs (Maniparambil et al., 2024; Schnaus et al., 2025, 2026), support a strong form of the claim.

The claim is contested. Once similarity measures are calibrated for model width and depth, much
apparent convergence disappears, and mainly local neighbourhood structure is shared (Gröger et al.,
2026). Which items relate to which converges more than distances do (You et al., 2026). With no pairs
at all, distribution matching "barely aligns" real modalities (Balestriero & LeCun, 2026b). Scoring
against a known ground truth, as here, avoids the calibration problem.

### 2.3 Identifiability up to symmetry

Syrota et al. (2026) prove that the alignment map between two models of the same data, learned
without pairs, is identifiable if and only if the data distribution breaks every symmetry of the
data. Otherwise it is fixed only up to those symmetries. Xu & Kanan (2026) show the same limit when
models are compared by their responses to shared stimuli: more data and more restarts do not remove
it, but stimuli designed to break the symmetry do. Gromov-Wasserstein matching has the same blind
spot (Demetci et al., 2024).

Across modalities, Balestriero & LeCun (2026) prove that joint-embedding models trained separately
on observations of one world agree up to a rotation. They note that next-step predictors are "a
prediction to test rather than a corollary". Earlier, a score for unpaired alignment of conceptual
systems was shown to favour structured, sensible mistakes (Roads & Love, 2020), and letters of
near-equal frequency were argued to be indistinguishable to an unsupervised learner given letter
frequencies alone (Pickett et al., 2024). Neither made quantitative predictions, fixed in advance,
of how often each confusion would occur.

The principle that a model can be recovered only up to a group is older. Independent component
analysis recovers its sources only up to their order, sign and scale (Hyvärinen & Oja, 2000).
Identifiable representation learning defines its results as recovery up to an equivalence class,
for example up to a permutation of latent components (Khemakhem et al., 2020). In that literature the
remaining permutation is a generic ambiguity, removed when results are evaluated; which components
it exchanges is not predicted.

### 2.4 Graded symmetry

Several lines of work grade an exact equivalence by how far it is from holding.

- Bisimulation metrics measure how far two states of a Markov decision process are from being
  equivalent, from differences between their transition distributions, and bound the resulting
  differences in value (Ferns, Panangaden & Precup, 2004).
- Approximate MDP homomorphisms score an aggregation of states by how far its transitions are from
  the original's, again to bound value loss (Ravindran & Barto, 2004).
- Approximately equivariant networks define approximate symmetry for dynamics as a bound on how far
  transforming and then stepping is from stepping and then transforming, and vary it in data (Wang,
  Walters & Yu, 2022).

All three use graded symmetry to bound value or to guide a model's design. None predicts how often
an unsupervised procedure confuses the entities a near-symmetry exchanges.

### 2.5 Unsupervised translation and decipherment

Word translation without parallel data succeeds between related languages and comparable corpora
(Conneau et al., 2018; Lample et al., 2018; Artetxe et al., 2018), and fails when the embedding
spaces differ in shape (Søgaard, Ruder & Vulić, 2018). In theory, translation without parallel data
is possible given common ground, and easier for richer languages. That theory assumes one world
contains the other, and leaves partial overlap open (Goldwasser et al., 2023). Translation of
languages invented by agents supports the "richer is easier" side (Levy et al., 2025).

Statistical decipherment reads ciphers, lost scripts and foreign text by fitting a model of the
hidden source, given a model of a known language (Knight et al., 2006; Snyder, Barzilay & Knight,
2010; Ravi & Knight, 2011; Luo, Cao & Barzilay, 2019). Grounded language learning matches sentences
to records of the world they describe (Liang, Jordan & Klein, 2009). Here the hidden source is the
world's history, and a separately trained perceiving model says which histories are possible.

### 2.6 Meaning from form

Against the view that form cannot yield meaning (Bender & Koller, 2020), meaning may arise from the
relations among a system's internal representations (Piantadosi & Hill, 2022). Text-only models
encode perceptual structure that can be mapped to grounded spaces (Abdou et al., 2021; Patel &
Pavlick, 2022). Those mappings use paired examples; this project uses none.

## 3. Research question and hypotheses

**Question.** Does a model trained only on the form of a language acquire representations that can
be matched, without supervision, to a perceiving model of the same world? If so, how much of the
meaning is fixed, and what remains undetermined?

**Claim under test.** Training on form alone recovers structure that matches perception-derived
structure up to, and only up to, the world's symmetries. Where a symmetry nearly holds, alignment
confuses the entities it exchanges, more often the more nearly it holds.

**Working definition.** A form-only model carries meaning, in the sense tested here, if an
unsupervised procedure can use it, together with a grounded model of the world, to map held-out
sentences onto the world states that generated them. The grounded model says which world histories
are possible. The words, and the form-only model's representations, are the evidence for choosing
between them. The procedure uses no labels, no probes trained on world facts and no paired examples.
Because the alignment step has access to both models, the experiment tests whether meaning can be
*recovered* from a form-only learner by matching it to a grounded one, not whether text alone
constitutes meaning.

| | Hypothesis | Falsified if |
|---|---|---|
| H1 | The language model encodes world state | State probes do no better than on the grammar-only control; or the model's predictions of causal consequences and the continuation test both do no better than on the scrambled-world control |
| H2 | The language model can be aligned with the world model with no paired data | Accuracy up to symmetry does not exceed the co-occurrence control and the scrambled-world control by the registered margin |
| H3 | Residual alignment errors follow the world's symmetries, and near-symmetries are confused in proportion to how nearly they hold | Confusions above the noise floor fall outside the predicted symmetries and near-symmetries; or confusion does not rise as violation rate falls; or it follows clearly different curves for different kinds of entity; or a confusion persists after its symmetry is broken beyond the registered amount |
| H4 | Alignment degrades gracefully as the described and observed worlds diverge, including when each describes things the other lacks | Accuracy collapses at small divergence, or falls as worlds become richer |

H3 is the central contribution, and H2 its precondition. H1 is a manipulation check: it confirms the
premise that the language model has learned its world. H4 maps the conditions under which the result
holds.

**Novelty.** That exact symmetries cannot be resolved follows from identifiability arguments as old
as independent component analysis. That weaker asymmetries are harder to resolve is the default
expectation for any consistent procedure. What is new is the combination: a pre-registered,
quantitative test, for discrete symmetries defined by a world's dynamics, of which entities two
separately trained models of different modalities confuse when aligned with no paired data, and how
often near-symmetries are confused as a function of quantities computed before training.

The exact-symmetry part tests whether a limit proven for two models of the same data (and for
joint-embedding models across modalities, up to a rotation) is observed in this setting. For the
graded part, we are not aware of prior work that makes or tests this kind of prediction. H4's
partial-overlap case is, as far as we know, also untested: the theory it comes from leaves it open.

## 4. Meaning up to symmetry

### 4.1 Automorphisms of a world

The world is a Markov chain over states $s$. Each state records where every agent is, whether it is
hungry, and where every object is. A step draws an event $e$ and a next state $s'$ with probability
$P(e, s' \mid s)$.

A relabelling $\sigma$ permutes the agents, the objects and the places, each among themselves, and
acts on states and events by renaming. It is an **automorphism** if it commutes with the dynamics:
relabelling and then stepping gives exactly the same probabilities as stepping and then relabelling.

$$P(\sigma e, \sigma s' \mid \sigma s) = P(e, s' \mid s) \quad \text{for every } s, e, s'.$$

This is the automorphism of a Markov decision process (Ravindran & Barto, 2003), with the
probabilities preserved and not only the outcomes. Automorphisms form a group. We compute it exactly,
by checking every relabelling against every reachable state.

Every episode starts with each agent and object at a uniformly random place, independently, with
nothing held or broken and no agent hungry, and episode lengths do not depend on the state. So the
starting distribution treats every entity alike, and is invariant too. Provided the renderers also treat relabelled entities
alike (Section 5.1), any data the world generates, in any modality, has exactly the same distribution
under an automorphism. No unsupervised procedure can then tell the true reading of the language from
its relabelled image. The best possible alignment is correct **up to the group**.

### 4.2 Near-symmetries

A relabelling that almost commutes with the dynamics is a **near-symmetry**. It receives two scores.
Both are computed from the simulator before any model is trained, as averages over states $s$
weighted by $w(s)$, the expected share of time the world spends in $s$ given the corpus's episode
lengths.

- The **violation rate** (the primary score) is the average total variation distance between the
  true and the relabelled transition distributions:
  $v(\sigma) = \sum_s w(s)\, \mathrm{TV}\big(P(\cdot \mid s),\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$.
  It measures how often relabelling and stepping disagree, on average over the states the world
  visits.
- The **symmetry cost** (the secondary score) is the average Kullback-Leibler divergence between
  them:
  $c(\sigma) = \sum_s w(s)\, \mathrm{KL}\big(P(\cdot \mid s) \,\|\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$.
  It measures how much less likely the world's own histories become when relabelled, in nats per
  step, after the "catastrophic cost" of Xu & Kanan (2026).

A relabelling counts as a near-symmetry only if its symmetry cost is finite, that is, if it never
makes an event the world can produce impossible. Exchanging an object that breaks with one that never
does can have a low violation rate, because breaks are rare. But a single break settles which is
which, so it is not a near-symmetry.

An exact symmetry has $v = c = 0$. We predict that the lower a near-symmetry's violation rate, the
more often alignment confuses the entities it exchanges. The violation rate is in the spirit of
bisimulation metrics (Ferns, Panangaden & Precup, 2004), which also grade an exact equivalence by
differences between transition distributions. But it measures something different: how far a
relabelling of the whole world is from commuting with the dynamics, rather than how far two states
are from being equivalent.

### 4.3 Predictions

- **Exact symmetries are a coin toss across pairs.** A single alignment outputs one reading, so an
  exact symmetry shows up across independently trained pairs, not within one. Interchangeable
  entities should be swapped in about half of the pairs, and never partly confused within a pair. A
  swap is counted from the reading a pair ends with.

  Because the two streams share no episodes, and names and appearances are drawn at random for each
  pair, a swap rate near 50% is expected by design from any method that cannot see the truth. For the
  same reason, the true reading and its swapped image score the same on average. Exact symmetries
  therefore test the design rather than the models: they check that nothing leaks between the
  streams or favours one naming. They also give the method's resolution: how far apart in score two
  equally right readings fall in a single pair, the yardstick for near-symmetries. The informative
  tests are the graded, intervention and noise-floor predictions below.

  For the swap to be free, the search must be able to reach every ordering of interchangeable
  entities. A search that broke ties by numbering would produce 50% from the numbering rather than
  from the evidence. So when the search's own test cannot decide between two readings, both are
  fitted from scratch in the same way and the better one is kept.

- **Near-symmetries are confused in proportion to how nearly they hold.** Confusion is counted at
  two levels: within a pair (the share of sentences decoded to the relabelled state) and across pairs
  (the share of pairs whose reading is the relabelled one). If the prediction is about the world
  rather than about particular entities, the same curve should serve places, agents and objects. It
  should also serve a symmetry broken through the dynamics alone as well as one broken through how
  often things happen. The levels are therefore matched on symmetry cost across kinds, and one series
  that mirrors the places keeps every word's frequency unchanged.

  An observer that knew the dynamics exactly would resolve every near-symmetry here from a training
  corpus. But the method fits each reading on 256 language episodes and chooses between readings on
  128 further held-aside episodes, about 6,800 sentences.
  Over those, the weakest near-symmetries give only 6-12 nats of evidence in total, about 0.001-0.002
  nats per sentence, and the strongest 690-1,700 nats, about 0.10-0.25 per sentence. Confusion therefore measures how the procedure uses limited evidence.

- **Breaking a symmetry removes its confusion and nothing else.** Above a registered violation rate,
  the confusion disappears and every other confusion is unchanged. Below it, the broken symmetry
  behaves as a near-symmetry. Breaking a symmetry need not guarantee recovery (Syrota et al., 2026,
  Appendix C), so how much asymmetry is needed is itself measured.

- **Nothing else is confused.** Above a noise floor, measured on a world built to have no
  symmetries, every systematic confusion corresponds to a symmetry or near-symmetry.

### 4.4 Why existing results do not settle these predictions

The identifiability theorem of Syrota et al. (2026) assumes both models describe one data set, and
its symmetries preserve distances between data points. Here the models see different modalities that
share only a world, and the symmetries are relabellings that commute with dynamics over time.

The theorem says nothing about near-symmetries. Its real-data near-symmetry, the left-right flip of
faces (CelebA), is one whose failure rate is neither predicted nor related to how nearly the flip
holds. The cross-modal result of Balestriero & LeCun (2026) covers joint-embedding objectives and a
continuous rotation, not next-step predictors and discrete relabellings.

## 5. Methods

### 5.1 Worlds

Each world is a small simulator of agents, objects and places with exact transition probabilities.
At each step one agent, chosen uniformly at random, acts. It moves to a neighbouring place, takes an
object at its place, drops what it holds, eats if hungry (at a feeding place, or an edible object it
holds), or waits. A fragile object breaks when dropped, and an eaten object is used up. After acting,
an agent that did not eat and is not already hungry becomes hungry with probability 1/5.

Symmetries are explicit and can be switched off one at a time, through habits (an agent prefers
moving to a place, or taking an object, by a given weight) and object-specific rates.

**The main worlds** are built for the main conditions and share nothing with the worlds the method
was developed on. The base world has:

- four places on a ring (the well, the meadow, the ford and the tower), with feeding at the well;
- two agents with identical rules;
- four objects: a jar that breaks when dropped, a pear that can be eaten, and a bead and a pin with
  identical roles.

It has 129,024 reachable states and exactly 8 automorphisms: every combination of the agent swap,
the place mirror (meadow and tower exchanged, with the well and the ford fixed) and the bead-pin swap.
Each of the three can be broken on its own by a single switch, while the other two stay exact.

Worlds derived from the base world supply the conditions of Section 6:

- the near-symmetry ladder (the place mirror broken by a habit, at four strengths);
- the flow mirror (the same mirror broken by a drift one way round the ring, which leaves how often
  each place is visited exactly equal);
- the object ladder (the bead-pin swap broken);
- the interventions (the agent swap broken);
- a noise-floor world with no symmetries;
- pairs of worlds that differ, for the overlap sweep, and worlds of three sizes, for the richness
  ladder.

**Two further worlds check the frozen method** before registration, and are used for nothing else.
Both have shapes no other world has.

- The **calibration world** has five places on a path with a branch (the forest and the lake both
  joined to the camp, then the field and the farm), with feeding at the farm; a bottle that breaks,
  an egg that can be eaten, and a ball; and two interchangeable agents. It has 4 automorphisms (the
  agent swap and the forest-lake mirror).
- The **rehearsal world** is built to the main worlds' size and make-up, as a triangle with a tail
  (the dairy joined to the market; the market, the chapel and the tavern joined to each other), with
  feeding at the dairy; a cup that breaks, a cake that can be eaten, and a button and a medal with
  identical roles; and two interchangeable agents. It has 8 automorphisms.

An earlier calibration world (four places in a Y) and an earlier rehearsal world (four places in a
diamond) were used during the method's development, and are retired.

**Renderer checks.** A renderer can break a symmetry of the simulator, for example by giving
interchangeable agents words of different lengths, or by drawing them at fixed screen positions.
Every symmetry of every main, calibration and rehearsal world is verified to survive both renderers
before its prediction is registered.

### 5.2 Data streams

Each pair draws two corpora from independently generated episodes, with independent random seeds
and lengths drawn uniformly from 20 to 60 steps. Nothing about episode boundaries, lengths or timing
lines up between the streams. Each corpus has 50,000 episodes; 10% are held out, and 300 of the
held-out language episodes are decoded and scored per pair.

**Language.** Each episode opens with sentences saying where everything starts. Then each event, and
each change it causes (an object breaking, an agent becoming hungry), is rendered as a sentence in an
invented subject-object-verb language with case and tense endings. With probability 0.1 per step a
past-tense sentence recaps an earlier event. A world of the main worlds' make-up gives about 53
sentences per episode.

Every word for an agent, object, place or action is generated at random for each pair. It is kept
only if it is at least three edits from the English words for its meaning, and at least two edits
from each of the 20,000 most common English words; this check is automated. Words are split into
stems and endings, which the models read as tokens. Two sentences from the pilot: *tofem ledol -af
rizud -az* ("Tofem goes to the bush") and *tofem tevuv -ev kipon -az* ("Tofem takes the stone").

**Grid video** (the main observation format). Each frame is a small grid of cells with yes/no
channels. Each place is a patch of cells. Each agent and object is drawn as one cell, in a channel
of its own appearance (an agent normal or hungry, a fragile object intact or broken), and a carried
object shares its carrier's cell. Where within its patch a thing is drawn is random, and nothing
marks which agent acted. Which channel draws which entity, and which patch shows which place, are
assigned at random for each pair, so interchangeable agents differ only by an arbitrary colour.

**State vectors** (a comparison format). Each frame lists every fact as a yes/no value, in an order
shuffled for each pair, with no labels, and marks which agent acted, which grid video does not show.
The gap between the two formats measures what perception must discover, together with what the
actor mark gives.

### 5.3 Models

Both models are small transformers trained from scratch, with no pretrained weights or tokenisers.

- **Language model** (6 layers, width 256; about 6.5 million parameters, a quarter of them in a
  decoder used only in training). It predicts the next token. At each sentence end it also
  compresses its state into a 64-number **summary**, which must predict the next 48 tokens on its
  own, through the training-only decoder. This pushes the summary to hold the state of the world. It
  trains for a fixed 50,000 steps.
- **World model** (4 layers, width 128). It predicts the next frame one value at a time, so it gives
  the probability of a whole frame and can judge which changes are realistic (cf. Bruce et al., 2024;
  Schmidt & Jiang, 2024). It trains for a fixed 20,000 steps.

In grid video, the cell in which a thing is drawn within its patch is random and carries nothing. So
the world model is trained on frames redrawn from the facts found in each frame. Those facts (which
channels draw things, which patches are places, which appearances belong together) are found from
the grid stream's own statistics, with no labels.

### 5.4 Alignment by decipherment

The language stream is read as a code for a hidden sequence of world states, much as a cipher is
read as a code for a hidden plain text. No labels or paired examples are used. The steps are:

1. **The world's possible changes.** Every kind of change the observation stream shows (which facts
   switch on and off) is considered wherever it could apply. The world model scores each. From each
   state, a change is kept as possible if the world model gives it at least a thousandth of the
   probability of that state's most likely change. This gives a graph of states and possible
   changes; at the main worlds' size, about 125,000 states and 1.5 million changes.
2. **Candidate readings.** A reading assigns each word for a thing or place to an entity of the
   observation stream. Every relabelling within each kind is allowed, including the world's
   symmetries, and so are readings in which one word names nothing observed or one observed thing
   has no word (needed when the two worlds differ). Readings are ranked by how well raw word counts
   agree with the frames' statistics.
3. **Fitting a reading.** A reading is fitted on 256 language episodes from the training split.
   Under the reading, the method works out exactly how likely each possible history of each episode
   is, given its sentences (the forward-backward algorithm over the graph).
   It then learns, by expectation-maximisation, how each kind of fact tends to be put into words. It
   also learns how the language model's sentence summaries depend on the world state, and on the
   change that just happened. Entities of the same kind, such as two agents, share one wording model.
   A prior comes from the language model itself: which sentences, inserted after another in real
   contexts, undo that sentence's effect on its summary (as a drop undoes a take). Only sentences the
   corpus shows directly after the other count, so the model is never asked about sequences its data
   never contain. It seeds how the end
   of each fact is worded. The fit runs a fixed schedule: eight rounds on the words alone, then three that also use
   the summaries.
4. **Search.** The best-ranked reading is fitted first. Then each swap of two names that leads to
   another highly ranked reading is tried: the two names' learned wordings are cleared and briefly
   refitted, and the result is compared with an equally treated control. A swap is accepted or
   rejected if the difference exceeds three standard errors. Otherwise both readings are fitted from
   scratch, and the one with the better selection score is kept. Swaps accepted in the same pass are
   applied together only if the combined reading, fitted from scratch, scores better than the pass's
   starting point; otherwise they are tried one at a time. A swap rejected by more than ten standard
   errors is not tested again while its two slots hold the same names. A close call between the same two names
   is settled by fits from scratch at most twice; later passes then leave it as settled. The
   search stops when a pass changes nothing, after at most four passes.
5. **Selection score.** Each fit is scored by how well it predicts 128 language episodes set aside
   from fitting, in nats per sentence. These come from the training split, never from the held-out
   episodes used for scoring. The reading the search ends with is the pair's answer. It is scored
   against the truth only afterwards.

The fitting uses expected counts rather than sampled histories, so a fit depends on its random seed
only through rounding. Runs are made to reproduce exactly on the same GPU and software (Section
5.6).

**What is being tested.** The alignment is a hand-specified generative model of how a language
describes a world. It uses the two trained networks as the source of the world's possible changes
(the world model) and of evidence about the world's state (the language model's summaries). Its
readings are relabellings within each kind of entity, so it cannot confuse an agent with a place;
the question is which relabellings within a kind it makes. Its conclusions are therefore about
recovering meaning with this procedure and these models. The controls of Section 6.2 measure what
each trained network contributes.

### 5.5 Scoring and diagnosis

Each sentence of the scored episodes is decoded to a world state, and counts as correct only if
every fact is right. Accuracy is reported raw and up to the symmetry group: a sentence also counts as correct if
the decoded state matches any image of the true state under an automorphism. Full per-fact confusion
matrices are reported.

Because the true reading is known, the selection score is also computed for the true reading, fitted
by the identical procedure. This **objective diagnostic** sorts a wrong reading into one of three
cases:

- it scores clearly better than the truth: the models encode the world differently;
- it scores the same as the truth, within three standard errors of their paired difference: the
  ambiguity is genuine, as predicted for exact symmetries;
- it scores clearly worse: the method's own score preferred the truth, and the search failed to find
  it.

Search failures are left out of the test that nothing else is confused, and reported beside every
other result; the graded test counts every pair's reading as it stands.

### 5.6 Freezing the method, and reproducibility

The method and its settings were developed on a pilot world and worlds derived from it. For its cost
and behaviour at the main worlds' size, it was also developed on one pair of the earlier rehearsal
world, with that pair's truth in view. That pair is used up and is not reused.

Before registration, the frozen method is run once on fresh pairs of the pilot-derived grid world,
once on the new calibration world and once on the new rehearsal world (in both observation formats),
with pass rules fixed in advance. It is then frozen before any main condition runs. All of the
method's settings are held in two configuration files (one for grid video, one for state vectors)
whose hashes are registered, and every pair runs through one command.

Every run records its configuration, seeds and code commit. From those alone it is meant to
reproduce exactly, on the same GPU and software (registered with the pre-registration): the corpora,
the trained models (training runs in PyTorch's deterministic mode), the search and the scores. This
holds at the main worlds' size too: with PyTorch's deterministic algorithms switched on, a fit
reproduces bit for bit whatever ran before it in the process, at no cost in speed. A test runs a small pair
through the whole pipeline and compares a fingerprint of its results with one recorded at
registration, so later code changes can be checked against it.

## 6. Experimental design

### 6.1 Conditions

| Condition | Observation format | World(s) | Pairs | Purpose |
|---|---|---|---|---|
| Exact symmetries | state vectors | base | 132 | H2; H3 swap rates and resolution |
| Near-symmetry ladder | grid video | place mirror broken by a habit, 4 strengths (violation rates 1.2-20.7%) | 15 per level | H2; H3 graded prediction |
| Flow mirror | grid video | place mirror broken through the dynamics alone, 3 strengths (1.2-14.5%), visit frequencies unchanged | 15 per level | H2; H3 graded prediction; the word-frequency rival |
| Object ladder | grid video | bead-pin swap broken, 3 strengths (1.1-11.9%) | 15 per level | H2; H3 graded prediction |
| Interventions | grid video | agent swap broken, 3 strengths (2.2-16.7%) | 10 per level | H2; H3 interventions and graded prediction |
| Noise floor | grid video | every entity told apart | 10 | H2; H3 noise floor |
| Overlap sweep | grid video | 4 levels, from identical worlds to worlds each lacking an event the other has | 10 per level | H4 |
| Richness ladder | grid video | identical worlds at 3 sizes, every symmetry kept (the base size is overlap level 1) | 10 per extra level | H4 |
| Scrambled world | grid video | scrambled world | 10 | H1 and H2 control |
| Grammar only | language only | base | 10 | H1 control |
| Cipher | language only | base | 10 | same-modality reference |
| Calibration | grid video | calibration world | 3 | method check before registration (not a test) |
| Rehearsal | grid video; state vectors | rehearsal world | 1 each | size and cost check before registration (not a test) |

The unit of analysis is an independent pair: one independently drawn corpus pair, one trained model
pair and its alignment. Each condition has at least 10 pairs. Power analyses in the pre-registration
set 132 pairs for the exact-symmetry swap rates and 15 per level of the ladder, the flow mirror and
the object ladder. The other conditions use the 10-pair floor, with tests chosen to be able to reach
significance at that size.

In all, the main conditions have 392 trained model pairs (132 state-vector, 260 grid-video), plus 10
grammar-only language models and 10 cipher pairs. Two fresh confirmation pairs of the pilot-derived
world and the calibration and rehearsal pairs (5) are run before registration and are not part of
any test.

### 6.2 Controls

| Control | What it is | What it rules out |
|---|---|---|
| Co-occurrence alignment | The same method with both trained models removed: changes counted from the observation stream, and the words alone as evidence | Success that needs no learned model |
| Lookup-table world model | The world model replaced by counts of the changes seen in the observation stream; the language model kept | Success that needs no learned model of perception |
| Scrambled world | The base world's entities and events, but every consequence drawn at a rate shared by all entities, matched to the base world's on average | Alignment from co-occurrence rather than causal structure |
| Grammar only | A base-world language stream with every word redrawn at random within its kind, keeping word frequencies and sentence frames | Apparent world knowledge that is syntax or formatting alone |
| Symmetry-free world | The noise-floor world, built to have no automorphisms | Sets the noise floor for H3 |
| Cipher of a language stream | A second language stream in the same vocabulary, every token substituted at random, deciphered against a model of a plain stream | A same-modality reference: the same-kind-of-data case the 2026 proof covers, beside the cross-modal result |
| Identical worlds | Both streams from the same world, different episodes | Easiest point of the H4 sweep |

The cipher is deciphered by expectation-maximisation in the classic form (Knight et al., 2006),
against a trigram model of a plain stream, rather than by the main method, because a cipher has no
frames to be read against. The scrambled world has every relabelling as a symmetry, so it is scored
up to the base world's group, the same measure as the conditions it is compared with.

### 6.3 Measures for H1

- **State probes.** At every sentence end, a linear probe per fact reads the true state from the
  language model's last layer. It is fitted on training episodes and scored on held-out ones.
  Two-layer probes are reported beside them.
- **Causal consequences.** A probe fitted on true labels can learn a rule itself: in the base world
  only the jar breaks, so the dropped object's word alone predicts the break. Consequences are
  therefore measured by the model's own predictions: after each held-out drop, whether the model
  predicts the "breaks" sentence exactly when the object broke, scored as a gain over always
  predicting the more common outcome (in the base world a model that knows nothing would already be
  right about 82% of the time, because most dropped objects don't break).
- **Continuation test.** An adaptation of the compression and distinction measures of Vafa et al.
  (2024) to random dynamics, scored as rates. Histories that end in the same state should lead the
  model to the same next-sentence distribution; histories that end in states with different dynamics
  should lead to different ones.
- **Interventions** on hidden activations along probe directions (Li et al., 2023) are exploratory.

## 7. Analysis plan

All predictions, thresholds and tests are fixed in the pre-registration before any main condition
runs, following the pre-registration workshops at NeurIPS (2020 and 2021). In outline:

- **H1:** one-sided permutation tests across pairs, with a minimum difference of 10 points. State
  probes are compared with the grammar-only control, and every fact must pass. Consequences and the
  continuation test are compared with the scrambled-world control.
- **H2:** accuracy up to symmetry against each control separately, with a minimum effect fixed before
  registration (20 points: the rule fixes it from the method's development leads over its
  co-occurrence control, 48-63 points, all over 40), Holm-corrected across the 15 conditions in which it is tested. A secondary test
  asks whether the learned world model beats the lookup table.
- **H3, exact symmetries:** each swap rate is tested for equivalence to 50% (bounds 35-65%), a check
  that nothing leaks a preference, and within each pair the confusion must be all or nothing. The
  method's resolution (how far apart in score the true reading and its symmetric image fall, both
  fitted from scratch) is measured beside the score gaps of the most strongly broken
  near-symmetries, as the evidence behind the graded test.
- **H3, near-symmetries:** a rank correlation between violation rate and confusion in the registered
  direction, pooled over every kind of near-symmetry. A falsification test asks whether the kinds
  share one curve; its limited resolution is stated in advance. Two checks address word frequency
  as an alternative explanation: the flow mirror, where frequencies are equal, and the co-occurrence
  control's confusion.
- **H3, interventions:** above the registered violation rate (10%), the broken symmetry's swap rate
  falls below the exact-symmetry rate of 50%.
- **H3, nothing else:** every unpredicted confusion between same-kind entities is tested against a
  noise floor measured in a world with no symmetries, on the same class of exchange, with a
  correction across all such tests.
- **H4:** at each level of divergence, accuracy on the facts both worlds share must be shown to stay
  above half the identical-world accuracy on the same facts. Across the richness ladder, the richer
  world must be shown to lose no more than 10 points of per-fact accuracy. Where the two worlds
  differ, each can make entities interchangeable that the other tells apart, so accuracy is scored
  up to the symmetries of both.
- **Exploratory:** a zero-pair geometric baseline (Wasserstein Procrustes after Schnaus et al., 2026)
  beside every H2 result; whether the search's margins predict which readings to trust; whether
  per-fact knowledge in the language model predicts per-fact recovery; whether the direction of each
  exact symmetry's swap follows chance imbalances in the corpora; how much of that direction is set
  by the data and how much by training, by retraining with new training seeds; whether editing a
  corpus to reverse its chance imbalance reverses the swap (an exact counterfactual, possible because
  every stage reproduces exactly); and the cipher on every near-symmetry world, as a same-modality
  comparison.

Full confusion matrices, the objective diagnostic, every control, both observation formats and null
results are reported.

## 8. Preliminary results

All results in this section come from worlds used during development. None comes from a main world.

### 8.1 Pilot: state vectors

**Setting.** Two interchangeable agents, three objects (glass, stone, apple) and four places on a
path, with state-vector observations (45 yes/no facts per moment). An early version of the method
was developed on two corpus pairs, then frozen and run once on a third, untouched pair.

| Pair | Method | Lookup-table world model | Co-occurrence |
|---|---|---|---|
| 0 (development) | 64.7% | 61.9% | 0.8% |
| 1 (tuning) | 44.0% | 32.9% | 1.0% |
| 2 (confirmation) | 70.1% | 63.0% | 0.6% |
| Mean | 59.6% | 52.6% | 0.8% |

*Held-out sentences decoded to exactly the right world state, up to the agent swap. Chance is about
0.02%.*

That version found the true reading on all three pairs, up to the predicted agent swap. With both
trained models removed (the co-occurrence column), accuracy fell below 1%; the learned world model
added 3-11 points over the lookup table. Accuracy varied with a standard deviation of about 2.7
points between restarts of one pair and 15.8 points between the pairs' means, which is why the independent pair
is the unit of analysis.

A variant of the pilot world has the place mirror strongly broken (a violation rate of about 25%,
made by luring the agents towards one place; its pairs are called the "lured" pairs). On a fresh
pair of it, a later frozen version again selected the true reading (62.9% of held-out sentences
exactly right).

### 8.2 Earlier versions on grid video (superseded)

On the same pilot-derived world rendered as grid video, an earlier frozen version of the method was
run once on each of two fresh pairs:

| Fresh pair | Method | Lookup-table world model | Co-occurrence |
|---|---|---|---|
| 3 | 80.5% | 74.7% | 0.2% |
| 4 | 77.4% | 72.1% | 0.03% |

*Held-out sentences exactly right, up to the agent swap.*

Both selected the true reading. The last of these versions was confirmed with pass rules fixed in
advance: on a tuning pair (true reading selected; 61.0%), on a pair whose observation world lacks one
object (true reading selected, with the missing object's word left unmatched; 62.4% on shared
facts), and on state vectors (true reading selected, in its agent-swapped form; 65.8%). It also
passed a check on the earlier calibration world. But its search could not be afforded at the main
worlds' size, so the alignment was rebuilt.

### 8.3 The current method (development data only)

The rebuilt method, described in Section 5.4, infers exactly over the world's graph of possible
changes. With its final settings (all but length batching, which moved fits under the true reading
by at most 0.1 points; entry 144) and freshly trained models (of the language model's earlier v5
recipe on the tuning pairs, the registered v4 on the rehearsal pair), run end to end with no truth used
inside the method, it selects the true reading up to the world's symmetries on all three grid-video
development pairs: tuning pairs 1 and 2 at 87.3% and 92.3%, and the earlier rehearsal world (main
size) at 73.3% (entries 140, 143). Its first end-to-end runs, with development versions of the tie
rule and settings, were:

| Pair | Format | Reading selected | Accuracy up to symmetry | Search time |
|---|---|---|---|---|
| Tuning pair 1 (pilot-derived world) | grid video | true, up to the agent swap | 86.6% | 16 min |
| Tuning pair 2 (pilot-derived world) | grid video | true, up to the agent swap | 86.4% | 14 min |
| Earlier rehearsal world, pair 0 (main size) | grid video | true | 84.9% (every fact read correctly at least 96% of the time) | 53 min |
| Lured pair 0 (pilot-derived world) | state vectors | true | 69.7% | 43 min |

These are development results, not held-out ones; the search times are those of the development
versions. With verified passes alone the main-size search took 4.3 hours; with the final rule of at
most two tests per close call it ended on the same reading and score in 89 minutes (entry 143), before
the exact speed-ups and length batching of entry 144. The state-vector run used the current tie rule but predates the language model's support
rule and verified passes; state vectors are run again with the final method before registration
(the rehearsal world, Section 5.6).

Three further observations from development shaped the design:

- **Equally right readings can differ in score.** Fitted from scratch by a development version of the
  method (entries 135-136), the two namings of an exact symmetry differed by 0.0016 and 0.029 nats per
  sentence on the two tuning pairs, and by 0.041-0.061 on the rehearsal pair (with the final method,
  0.058 on tuning pair 2, entry 140). Every wrong reading tested trails the truth by at least 0.29 (0.29-1.96).
  (A second script gave 0.013-0.081 on the rehearsal pair: before the method ran with PyTorch's
  deterministic algorithms, a fit shifted by about 0.01 depending on what had run before it.) The first numbers are the
  method's resolution in a single pair, and they are comparable to the ideal evidence at the most
  strongly broken near-symmetries (0.10-0.25 per sentence; Section 4.3). So even strongly broken
  near-symmetries may often be confused, which the graded test measures.
- **No lean towards the starting reading.** A test that tries each swap from both sides found no
  lean on tuning pair 2 or the rehearsal pair (0.6 and 0.4 standard errors). On tuning pair 1 the
  brief refits leaned towards the swapped agents (8.3 standard errors), although the two namings
  fitted from scratch differ by only 0.0016. Since each pair's starting reading is random with
  respect to the truth, such a lean cannot bias swap rates across pairs, but it can decide a pair's
  naming without full fits.
- **The language model's training run matters.** Two language models with almost equal validation
  losses were each fitted under the true reading of the rehearsal pair: 80.3% and 69.4%. About two
  thirds of the gap came through the model's prior, the rest through its summaries. The prior was not noisy: built from
  four times as many contexts, each model's prior gave the same result. The weaker model's prior
  chose endings that cannot follow their onsets (that B "took" the vase ends B holding it), because
  the prior inserts sentences where the data never put them. The method now counts an ending only if
  the corpus shows it directly after the onset at least once. With that, the two models give 82.5%
  and 74.2%, and the tuning pairs rise from 79.2% to 82.3% and from 88.9% to 92.8% (entry 139).
  The two models had also been trained by two versions of the recipe, which differ only in how the
  summary's training targets are laid out in memory and compute the same loss. Further models showed
  the gap is not the recipe's (entries 141, 143-145): under the true reading the earlier recipe gave
  82.5%, 82.7% and 70.5%, the later one 72.8% and 74.2% (the first four with equal losses on both parts
  of what they are trained on). Models of either recipe read anywhere from about 70% to 83% under the
  true reading; the earlier recipe is the one registered. Validation loss does not predict which model the method reads well. The variance that remains
  between models adds noise, not bias, since each pair trains its own model, and the design absorbs
  it by using the pair as the unit; the fresh pairs checked before registration train their own
  models.

Every figure in this section is recorded in the project's experiment log (entries 134-143).

On the development pairs the current method's co-occurrence control reached 39.4%, 40.0% and 10.7%
with the search as registered (entry 142), and its lookup-table control 5.8% and 80.8% on the two
tuning pairs (entry 140, with the earlier search). Run end to end with freshly trained models, the frozen pipeline selected the true reading on tuning pair 2 (92.3%) but a
wrong one on pair 1 (6.0%), though the true reading scored far higher when fitted from scratch: the
search applied swaps that had each been tested alone all at once, and never checked its final move.
Each pass's move is now checked by a fit from scratch, and both pairs select the true reading (87.3%
and 92.3%).

### 8.4 Lessons that shaped the design

- **Matching representations directly fails in these worlds.** We tried aligning the two models'
  internal representations by their overall geometry: adversarially (in the style of vec2vec; Jha et
  al., 2025), by quadratic assignment (Schnaus et al., 2025) and by Wasserstein Procrustes (after
  Schnaus et al., 2026). All stayed at chance. A single moment does not reveal which places are next
  to which, so many wrong readings fit the static picture as well as the true one. What identifies
  the reading is the dynamics, which decipherment uses directly.
- **Early signs that symmetries shape the errors.** These are a handful of observations, not a test,
  but they motivate one. In pilot-derived worlds an earlier version confused relabellings with
  violation rates of 3-5% and rejected one of 25%. Each had infinite symmetry cost, so none was a
  near-symmetry in this study's sense. On the earlier calibration world, three
  of that version's six finalists were images of the true reading under the world's symmetries, and
  its search chose among them by fit quality alone.
- **Which naming a pair ends on can change its accuracy.** Under an exact symmetry the two namings are
  equally right, but two finite samples can pair their statistics better one way. Tuning pair 1
  decoded 79.2% under one naming of its agents and 86.6% under the other with a development version
  of the method (87.3% and 87.6% with the final one). So a close call is settled by fitting both
  namings from scratch and keeping the one with the higher selection score, rather than by a coin.
  That need not be the more accurate naming: with the development version, on tuning pair 2 the
  higher-scoring naming decoded 86.4% against 92.2%.
- **A small world needs little perception.** Where nearly every situation is seen, a lookup table of
  observed changes is almost as good a partner as a learned world model. The world model's
  contribution is tested properly only in richer worlds.

## 9. Expected outcomes and interpretation

Every outcome is informative; only the first supports the claim in full.

| Alignment (H2) | Symmetry match (H3) | Interpretation |
|---|---|---|
| Beats all controls | Errors match symmetries and near-symmetries | With this alignment procedure, a form-only model's structure can be matched to a perceiving model's up to the world's symmetries in closed worlds. The identifiability limit is observed across modalities and for symmetries of dynamics, and graded for near-symmetries |
| Beats all controls | Exact symmetries match; near-symmetry confusion doesn't track violation rate | The limit carries over for exact symmetries, but how nearly a symmetry holds doesn't predict its confusion; symmetry cost or properties of the models may explain it |
| Beats all controls | Errors don't match | Residual ambiguity comes from the models rather than the world; the objective diagnostic shows where the representations diverge |
| Partial: some entity types align | Errors match within aligned types | Meaning is recovered for some kinds of entity; which kinds, and why, becomes the main finding |
| Beats all controls, but the lookup table does as well | Tested as above | The language model aligns with the world, but a counted table is as good a partner as a learned world model; a richer world is needed |
| Matches the co-occurrence control only | Not tested | Meaning is recoverable from raw statistics; the learned models add nothing at this scale |
| Fails | Not tested | If H1 holds, the language model builds a world model in a format that doesn't line up with perception |

If H1 fails, the language model has not built a detectable world model at this scale, and alignment
results are interpreted with caution; the registered next step is a larger language model. The H4
curve, showing how fast alignment degrades as the two worlds diverge, is the most directly practical
output. At a distance, it bears on proposals for unsupervised translation of animal communication,
where overlap with the human world is unknown; this study's worlds are far too small to say more
than that.

## 10. Threats to validity and limitations

- **Leakage between streams.** Episodes for the two streams are generated independently, with random
  lengths and independent seeds.
- **Experimenter-supplied grounding.** Both renderers are designed. Grid video reduces this relative
  to state vectors; both are reported, and the gap is informative. In grid video the method reads
  frames through facts that a general procedure finds from the stream's own statistics.
- **Structure supplied to the aligner.** Grouping each stream's units into kinds (words into classes;
  frame values into things, places and appearances) is done by general procedures with no pairing
  and no ground truth. But the method assumes the kinds of thing a world contains, and that each
  sentence states one fact. These assumptions are reported.
- **An aligner that does the work.** Decipherment is itself a model of how words express facts. The
  co-occurrence and lookup-table controls run the identical procedure with the trained models
  removed.
- **Probes that mislead.** Addressed by combining linear and two-layer probes, consequences measured
  from the model's own predictions, and the continuation test.
- **Possible changes the world model rules out.** A change the world model wrongly scores as
  impossible can never be decoded. The share of the true held-out changes that the graph lacks is
  reported.
- **Method overfitting.** The method was developed on pilot-derived worlds and, for its behaviour at
  full size, on one pair of an earlier rehearsal world, in both cases with the truth in view. The
  choices made on that rehearsal pair are listed in the pre-registration. Before registration the
  frozen method is checked on fresh pilot-derived pairs and on two newly built worlds, with pass rules
  fixed in advance. The main conditions use worlds built separately, which the method has never seen.
- **Search failure mistaken for model failure.** Addressed by the objective diagnostic.
- **Renderer-induced asymmetry.** Addressed by the renderer checks.
- **Lexical leakage.** No pretrained components are used, and every word form passes an automated
  distance check against English.

**Limitations.** The results apply to closed synthetic worlds at small scale; extending them to
natural language and perception is a separate argument. The alignment step sees both models, so the
experiment tests recovery of meaning, not its possession by a text-only system. Small worlds may lack
the richness that makes alignment possible at scale, so null results are weaker evidence than
positive ones. Further limits of this design:

- The "perception" is minimal. Grid video has a few patches of cells with one-hot channels, and the
  world model sees frames redrawn from the facts found in them, close to a state vector with the
  layout hidden.
- The alignment procedure is hand-built, and assumes one fact per sentence and known kinds of entity.
  Its results describe that procedure with these models, not unpaired alignment in general.
- The search's test of a swap uses a standard error that covers the sampling of the held-aside
  episodes, not every source of variation between fits. Close calls are therefore settled by full
  fits from scratch, and swaps are counted from the final reading, not from the test's verdict.
- The ladder and the object ladder break their symmetries in ways that also change word frequencies.
  Only the flow mirror keeps frequencies equal. A graded result is attributed to the dynamics only as
  far as the flow mirror shows grading and the co-occurrence control rules out frequency elsewhere.
- Whether every kind of entity shares one curve is tested with coarse resolution. The study can
  detect one kind lying off the curve by a large factor, but not small differences between kinds.
- The method's accuracy depends strongly on the language model's training run (models trained the
  same way differ by up to about 12 points under the true reading). This widens the spread between
  pairs, which the power analyses did not model, so the registered tests may have somewhat less power
  than stated.
- The language model has no count-based replacement, so what it contributes is measured only by
  removing it, not against a simpler language model.
- Partial overlap is tested only up to one missing object or kind of event per world, the size the
  method's readings admit.
- Corpus size is fixed. How much asymmetry alignment needs should depend on how much data it sees, so
  the registered 10% threshold holds for this corpus size only.

**Open questions.** How large and rich must a world be before results transfer to real models? Is
violation rate or symmetry cost the better measure of a near-symmetry? Do larger models resolve
near-symmetries that smaller ones confuse, and is that better world modelling or exploitation of
renderer artefacts? Does the same limit apply on the observation side alone, for world models that
discover their own actions from video (Bruce et al., 2024)?

## 11. Work plan and resources

The work runs in five gated phases at single-GPU scale; no phase starts until the previous gate is
met.

| Phase | Gate | Status |
|---|---|---|
| 1. Pilot | Alignment beats the co-occurrence control; variance estimated | Complete |
| 2. Literature and novelty check (42 sources, each read beyond its abstract) | Design confirmed as novel, or adjusted | Complete (design adjusted) |
| 3. Worlds, streams, controls and pre-registration | Pre-registration published | In progress |
| 4. Train and align the main conditions and controls | H1 sanity check passes (otherwise scale up the model or world) | Planned |
| 5. Sweeps, analysis and publication | — | Planned |

**Model pairs.** 392 in the registered conditions (132 state-vector, 260 grid-video), plus 10
grammar-only language models, 10 cipher pairs, and 2 confirmation and 5 calibration and rehearsal
pairs run before registration. Later sweeps over corpus size and model size are not registered, and run only as the
remaining budget allows.

**Compute.** On a single GPU (an NVIDIA RTX 3070 Ti laptop GPU), measured end to end on the earlier
rehearsal world (main size); searches run alone on the machine (a busy processor slowed a fit by
about a third):

- grid-video pair: training the two models about 42 minutes; the search 67 minutes with the
  frozen settings; the scoring stage about 7.5 minutes before the speed changes of entries 143-144
  [TBD: after them];
- the registered grid-video pairs: [TBD];
- state-vector pairs: [TBD, from the main-size state-vector check before registration];
- the co-occurrence control's search: 6-42 minutes a pair on the development pairs.

The budget is 2,000-3,000 GPU-hours. It leaves room for reruns, and for the registered fallback if
H1 fails: a larger language model, which would add about 4.4 GPU-hours per pair (about 1,700
GPU-hours if every main pair were rerun) [TBD: confirmed against the measured cost of the main
conditions]. The pre-registration fixes the order in which
conditions would be rerun if the budget runs out.

**People.** One researcher full-time [TBD: whether others contribute, and how they are credited].

**Outputs.** Open-source simulator and renderers, the pre-registration, datasets, trained models,
code and a paper, null results included.

**Data and code availability.** All code, configurations, corpus seeds, trained models and alignment
outputs will be released with the results, with a manifest of every pair's fingerprint (hashes of its
corpora, trained models, search outputs and scores). Every run can be regenerated from its recorded
configuration, seeds and code commit, and checked against its fingerprint bit for bit on the same GPU
and software.

**Use of AI tools.** AI tools assisted with code, analysis and drafting. The author takes full
responsibility for the content.

## References

- Abdou, Kulmizev, Hershcovich, Frank, Pavlick & Søgaard (2021). [Can language models encode perceptual structure without grounding? A case study in color](https://aclanthology.org/2021.conll-1.9/). *CoNLL 2021*.
- Artetxe, Labaka, Agirre & Cho (2018). [Unsupervised neural machine translation](https://arxiv.org/abs/1710.11041). *ICLR 2018*.
- Balestriero & LeCun (2026). [Proving and improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302). Preprint.
- Balestriero & LeCun (2026b). [Platonic reasoning: open-world multimodal reasoning without training on paired data](https://arxiv.org/abs/2611.41696). Preprint.
- Bender & Koller (2020). [Climbing towards NLU: on meaning, form, and understanding in the age of data](https://aclanthology.org/2020.acl-main.463.pdf). *ACL 2020*.
- Bruce et al. (2024). [Genie: generative interactive environments](https://arxiv.org/abs/2402.15391). *ICML 2024*.
- Conneau, Lample, Ranzato, Denoyer & Jégou (2018). [Word translation without parallel data](https://arxiv.org/abs/1710.04087). *ICLR 2018*.
- Demetci, Tran, Redko & Singh (2024). [Breaking isometric ties and introducing priors in Gromov-Wasserstein distances](https://proceedings.mlr.press/v238/demetci24a.html). *AISTATS 2024*.
- Ferns, Panangaden & Precup (2004). [Metrics for finite Markov decision processes](https://arxiv.org/abs/1207.4114). *UAI 2004*.
- Goldwasser, Gruber, Kalai & Paradise (2023). [A theory of unsupervised translation motivated by understanding animal communication](https://arxiv.org/abs/2211.11081).
- Gröger, Wen & Brbić (2026). [Revisiting the Platonic Representation Hypothesis: an Aristotelian view](https://arxiv.org/abs/2602.14486). *ICML 2026*.
- Huh, Cheung, Wang & Isola (2024). [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987).
- Hyvärinen & Oja (2000). [Independent component analysis: algorithms and applications](https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf). *Neural Networks* 13(4-5), 411-430.
- Jha, Zhang, Shmatikov & Morris (2025). [Harnessing the universal geometry of embeddings](https://arxiv.org/abs/2505.12540).
- Jin & Rinard (2024). [Emergent representations of program semantics in language models trained on programs](https://proceedings.mlr.press/v235/jin24e.html). *ICML 2024*.
- Khemakhem, Kingma, Monti & Hyvärinen (2020). [Variational autoencoders and nonlinear ICA: a unifying framework](https://arxiv.org/abs/1907.04809). *AISTATS 2020*.
- Knight, Nair, Rathod & Yamada (2006). [Unsupervised analysis for decipherment problems](https://aclanthology.org/P06-2065/). *COLING/ACL 2006*.
- Lample, Conneau, Denoyer & Ranzato (2018). [Unsupervised machine translation using monolingual corpora only](https://arxiv.org/abs/1711.00043). *ICLR 2018*.
- Levy, Paradise, Carmeli, Meir, Goldwasser & Belinkov (2025). [Unsupervised translation of emergent communication](https://arxiv.org/abs/2502.07552). *AAAI 2025*.
- Li et al. (2023). [Emergent world representations: exploring a sequence model trained on a synthetic task](https://arxiv.org/abs/2210.13382). Code: [othello_world](https://github.com/likenneth/othello_world).
- Li, Nye & Andreas (2021). [Implicit representations of meaning in neural language models](https://aclanthology.org/2021.acl-long.143/). *ACL 2021*.
- Liang, Jordan & Klein (2009). [Learning semantic correspondences with less supervision](https://aclanthology.org/P09-1011/). *ACL 2009*.
- Luo, Cao & Barzilay (2019). [Neural decipherment via minimum-cost flow: from Ugaritic to Linear B](https://aclanthology.org/P19-1303/). *ACL 2019*.
- Maniparambil et al. (2024). [Do vision and language encoders represent the world similarly?](https://arxiv.org/abs/2401.05224) *CVPR 2024*.
- Nanda, Lee & Wattenberg (2023). [Emergent linear representations in world models of self-supervised sequence models](https://arxiv.org/abs/2309.00941). *BlackboxNLP 2023*.
- NeurIPS pre-registration workshops: [2020](https://neurips.cc/virtual/2020/workshop/16158) and [2021](https://neurips.cc/virtual/2021/workshop/21885).
- Newman, M. H. A. (1928). [Mr. Russell's "Causal Theory of Perception"](https://doi.org/10.1093/mind/XXXVII.146.137). *Mind* 37(146), 137-148.
- Patel & Pavlick (2022). [Mapping language models to grounded conceptual spaces](https://iclr.cc/virtual/2022/poster/5992). *ICLR 2022*.
- Piantadosi & Hill (2022). [Meaning without reference in large language models](https://arxiv.org/abs/2208.02957).
- Pickett, Nain, Modayil & Jones (2024). [The ungrounded alignment problem](https://arxiv.org/abs/2408.04242). Preprint.
- Ravi & Knight (2011). [Deciphering foreign language](https://aclanthology.org/P11-1002/). *ACL 2011*.
- Ravindran & Barto (2003). [SMDP homomorphisms: an algebraic approach to abstraction in semi-Markov decision processes](https://ijcai.org/proceedings/2003/144). *IJCAI 2003*.
- Ravindran & Barto (2004). [Approximate homomorphisms: a framework for non-exact minimization in Markov decision processes](https://all.cs.umass.edu/pubs/2004/ravindran_b_KBCS04.pdf). *KBCS 2004*.
- Roads & Love (2020). [Learning as the unsupervised alignment of conceptual systems](https://arxiv.org/abs/1906.09012). *Nature Machine Intelligence*.
- Schmidt & Jiang (2024). [Learning to act without actions](https://arxiv.org/abs/2312.10812). *ICLR 2024*.
- Schnaus, Araslanov & Cremers (2025). [It's a (blind) match! Towards vision-language correspondence without parallel data](https://arxiv.org/abs/2503.24129).
- Schnaus, Dagès, Cremers, Wang & Isola (2026). [Shared geometry as a Rosetta stone: cross-modal alignment without paired data](https://arxiv.org/abs/2610.09411). Preprint.
- Snyder, Barzilay & Knight (2010). [A statistical model for lost language decipherment](https://aclanthology.org/P10-1107/). *ACL 2010*.
- Søgaard, Ruder & Vulić (2018). [On the limitations of unsupervised bilingual dictionary induction](https://aclanthology.org/P18-1072/). *ACL 2018*.
- Syrota, Lopez i Serrano, Franck & Hauberg (2026). [Identifiable alignment of unpaired representations](https://arxiv.org/abs/2611.11460). Preprint.
- Vafa, Chen, Rambachan, Kleinberg & Mullainathan (2024). [Evaluating the world model implicit in a generative model](https://arxiv.org/abs/2406.03689). *NeurIPS 2024*.
- Wang, Walters & Yu (2022). [Approximately equivariant networks for imperfectly symmetric dynamics](https://arxiv.org/abs/2201.11969). *ICML 2022*.
- Xu & Kanan (2026). [More data cannot break a symmetry: identifiability by design](https://arxiv.org/abs/2608.27651). Preprint.
- You, Jang, Mo & Jung (2026). [What converges in the Platonic Representation Hypothesis? Structure over geometry](https://arxiv.org/abs/2609.27252). Preprint.
