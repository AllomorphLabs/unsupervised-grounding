# Predicting the Limits of Unsupervised Grounding

**Shane Armstrong**, Allomorph Labs

Research proposal · Version 3 · 2 December 2026

*Supersedes the versions of 20 November ([version 1](proposal-v1.md)) and 25 November 2026. Also
available as a Word document:
[predicting-the-limits-of-unsupervised-grounding.docx](https://allomorphlabs.com/proposals/predicting-the-limits-of-unsupervised-grounding.docx).
The confirmatory tests are fixed in the accompanying [pre-registration](preregistration.md).*

## Lay summary

When a machine works out what an unknown language means without a dictionary, some mistakes are
unavoidable. If two things in the world behave in exactly the same way, nothing in the data says
which word names which, and the best any method can do is guess. This project predicts, before the
experiment runs, which mistakes should be unavoidable, and then checks whether they are.

We build a small simulated world with agents, objects and places, and generate two kinds of data
about it that never overlap: descriptions in an invented language, and silent pixel-grid recordings.
One model learns from each. We then decode the language using only what the recording model knows,
with no translated examples, and score every answer against the simulator's ground truth. In
pilot work, earlier versions of the decoding recovered 63-81% of new sentences exactly, on data held
back from development. The question now is
whether its remaining errors are the ones the world's symmetries force, whether near-symmetries are
confused in proportion to how nearly they hold, and how decoding degrades when the two data sources
describe partly different worlds. In a small, fully controlled setting, the answer is a data point
on an old question, how much of meaning can be recovered from patterns alone, and on a practical
one: which translations to trust when decoding a communication system nobody has a dictionary for.

## Abstract

We test whether the errors of unsupervised grounding can be predicted in advance from the symmetries
of the world being described. A simulated world produces two independent data streams: descriptions
in an invented language and non-linguistic observations rendered as grid videos. A next-token
language model is trained on the first and a next-frame world model on the second, each from
scratch and from different episodes. The two are aligned with no paired data by decipherment: the
language is read as a code for world histories proposed by the world model, and every resulting
mapping is scored against the simulator's ground truth.

Structure can identify meaning only up to the world's automorphisms, the relabellings of entities
that leave every rule unchanged. This limit has recently been proven for two models of the same data
(Syrota et al., 2026) and shown on static stimuli (Xu & Kanan, 2026); for joint-embedding models of
different modalities, representations are identified up to a rotation (Balestriero & LeCun, 2026).
Our setting lies outside these results: the models are next-step predictors of two modalities that
share a world but no data, and the symmetries are discrete automorphisms of the world's dynamics.
Because the world is built, its symmetries and near-symmetries are computed before any model is
trained, and the errors they imply are pre-registered. We test three predictions: errors above a
measured noise floor fall exactly on the predicted symmetries; near-symmetries are confused more
often the more nearly they hold, along one curve whatever kind of entity they exchange and however
they are broken; and each confusion disappears when its symmetry is broken beyond a
registered amount. We also measure how alignment degrades when each stream describes things the
other lacks, a case left open by the theory of unsupervised translation (Goldwasser et al., 2023).

Pilot work suggests the approach is feasible: on fresh pairs of models, earlier frozen versions of
the method decoded 63-70% of held-out sentences into exactly the right world state from state-vector
observations, and 77-81% from grid video, against under 1% for the same method without the trained
models; the final version decoded 61-66% on the pairs used to confirm it, which included a tuning
pair and a pair with a strongly broken symmetry.

**Keywords:** unsupervised grounding, identifiability, symmetry, decipherment, world models,
representational convergence, pre-registration

## 1. Introduction

Language models trained only to predict the next token show abilities that look like
understanding. Whether such models acquire meaning, and if so how much of it, remains contested. One
view holds that a system trained on linguistic form alone cannot learn meaning, because meaning is
the relation between form and something outside language (Bender & Koller, 2020). Another holds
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
2026). We test whether it carries over to two modalities that share a world but no data, predict it
quantitatively for symmetries that only nearly hold, and measure what happens when the two worlds
only partly overlap.

## 2. Background

### 2.1 World models in sequence models

Predicting text well may require modelling the process that generated it. A transformer trained
only on Othello move sequences developed an internal board representation, read out by nonlinear
probes and editable to change its predictions (Li et al., 2023); related work finds entity states in
language models (Li, Nye & Andreas, 2021) and program semantics in models of code (Jin & Rinard,
2024). Probes can mislead in both directions. A powerful probe can find structure the model does not
use, and a linear probe can miss a world model stored in a different frame of reference (Nanda, Lee
& Wattenberg, 2023). A model can also pass probe tests while holding an incoherent world model,
which sequence-level tests based on the Myhill-Nerode theorem detect (Vafa et al., 2024).

### 2.2 Representational convergence

The Platonic Representation Hypothesis (Huh et al., 2024) proposes that models trained on different
data and modalities converge on a shared statistical model of reality. Unpaired translation between
text-embedding spaces (Jha et al., 2025) and matching of vision and language embeddings with few or
no pairs (Maniparambil et al., 2024; Schnaus et al., 2025, 2026) support a strong form of the claim.
It is contested: once similarity measures are calibrated for model width and depth, much apparent
convergence disappears and mainly local neighbourhood structure is shared (Gröger et al., 2026);
which items relate to which converges more than distances do (You et al., 2026). With no pairs at
all, distribution matching barely aligns real modalities (Balestriero & LeCun, 2026b). Scoring
against a known ground truth, as here, avoids the calibration problem.

### 2.3 Identifiability up to symmetry

Syrota et al. (2026) prove that aligning two models of the same data without pairs recovers the true
correspondence if and only if the data distribution breaks every symmetry of the data; otherwise the
correspondence is fixed only up to those symmetries. Xu & Kanan (2026) show the same limit in
comparisons of models' responses to shared stimuli: more data and more restarts do not remove it,
but stimuli designed to break the symmetry do. Gromov-Wasserstein matching has the same blind spot
(Demetci et al., 2024). Across modalities, Balestriero & LeCun (2026) prove that joint-embedding
models trained separately on observations of one world agree up to a rotation, and note that
next-step predictors are "a prediction to test rather than a corollary". Earlier, unpaired alignment
of conceptual systems was observed to make structured, sensible mistakes (Roads & Love, 2020), and
an unsupervised letter learner to confuse letters of near-equal frequency (Pickett et al., 2024);
neither predicted which mistakes would occur.

The principle that a model can be recovered only up to a group is older. Independent component
analysis recovers its sources only up to their order, sign and scale (Hyvärinen & Oja, 2000), and
identifiable representation learning defines its results as recovery up to an equivalence class,
for example up to a permutation of latent components (Khemakhem et al., 2020). In that literature
the remaining permutation is a generic ambiguity, removed when results are evaluated; which
components it exchanges is not predicted.

### 2.4 Graded symmetry

Several lines of work grade an exact equivalence by how far it is from holding. Bisimulation metrics
measure how far two states of a Markov decision process are from being equivalent, from differences
between their transition distributions, and bound the resulting differences in value (Ferns,
Panangaden & Precup, 2004). Approximate MDP homomorphisms score an aggregation by how far its
transitions are from the original's, again to bound value loss (Ravindran & Barto, 2004).
Approximately equivariant networks define approximate symmetry for dynamics, as a bound on how far
transforming and then stepping is from stepping and then transforming, and vary it in data (Wang,
Walters & Yu, 2022). All three use graded symmetry to bound value or to guide a model's design; none
predicts how often an unsupervised procedure confuses the entities a near-symmetry exchanges.

### 2.5 Unsupervised translation and decipherment

Word translation without parallel data succeeds between related languages and comparable corpora
(Conneau et al., 2018; Lample et al., 2018; Artetxe et al., 2018) and fails when the embedding spaces
differ in shape (Søgaard, Ruder & Vulić, 2018). In theory, translation without parallel data is
possible given common ground and easier for richer languages, but the theory assumes one world
contains the other and leaves partial overlap open (Goldwasser et al., 2023); translation of
languages invented by agents supports the "richer is easier" side (Levy et al., 2025). Statistical
decipherment reads ciphers, lost scripts and foreign text by fitting a model of the hidden source
given a model of a known language (Knight et al., 2006; Snyder, Barzilay & Knight, 2010; Ravi &
Knight, 2011; Luo, Cao & Barzilay, 2019), and grounded language learning matches sentences to
records of the world they describe (Liang, Jordan & Klein, 2009). Here the hidden source is the
world state, proposed by a separately trained perceiving model.

### 2.6 Meaning from form

Against the view that form cannot yield meaning (Bender & Koller, 2020), meaning may arise from the
relations among a system's internal representations (Piantadosi & Hill, 2022), and text-only models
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
sentences onto the world states that generated them. The grounded model proposes possible world
histories; the words and the form-only model's representations are the evidence for choosing
between them. The procedure uses no labels, no probes trained on world facts and no paired examples.
Because the alignment step has access to both models, the experiment tests whether meaning can be
*recovered* from a form-only learner by matching it to a grounded one, not whether text alone
constitutes meaning.

| | Hypothesis | Falsified if |
|---|---|---|
| H1 | The language model encodes world state | State probes do no better than on the grammar-only control, or the model's predictions of causal consequences and the continuation test do no better than on the scrambled-world control |
| H2 | The language model can be aligned with the world model with no paired data | Accuracy up to symmetry does not exceed the co-occurrence baseline and the scrambled-world control |
| H3 | Residual alignment errors follow the world's symmetries, and near-symmetries are confused in proportion to how nearly they hold | Model-attributable errors above the noise floor fall outside the predicted symmetries and near-symmetries; or confusion does not rise as violation rate falls, or follows a different curve for different kinds of entity; or a confusion persists after its symmetry is broken beyond the registered amount |
| H4 | Alignment degrades gracefully as the described and observed worlds diverge, including when each describes things the other lacks | Accuracy collapses at small divergence, or falls as worlds become richer |

H3 is the central contribution and H2 its precondition. H1 is a manipulation check, confirming the
premise that the language model has learned its world; H4 maps the conditions under which the
result holds.

**Novelty.** That exact symmetries cannot be resolved follows from identifiability arguments as old
as independent component analysis, and that weaker asymmetries are harder to resolve is the default
expectation for any consistent procedure. What is new is the combination: a pre-registered,
quantitative test, for discrete symmetries defined by a world's dynamics, of which entities two
separately trained models of different modalities confuse when aligned with no paired data, and how
often near-symmetries are confused as a function of quantities computed before training. The
exact-symmetry part tests whether a limit proven for two models of the same data, and for
joint-embedding models across modalities up to a rotation, is observed in this setting; for the
graded part, we are not aware of prior work that makes or tests this kind of prediction. H4's
partial-overlap case is, as far as we know, also untested: the theory it comes from leaves it open.

## 4. Meaning up to symmetry

### 4.1 Automorphisms of a world

The world is a Markov chain over states $s \in S$, each recording where every agent is, whether it
is hungry, and where every object is. A step draws an event $e$ and a next state $s'$ with
probability $P(e, s' \mid s)$. A relabelling $\sigma$ permutes the agents, the objects and the
places, each among themselves, and acts on states and events by renaming. It is an **automorphism**
if it commutes with the dynamics:

$$P(\sigma e, \sigma s' \mid \sigma s) = P(e, s' \mid s) \quad \text{for every } s, e, s'.$$

This is the automorphism of a Markov decision process (Ravindran & Barto, 2003) with the
probabilities preserved, not only the outcomes. Automorphisms form a group, computed exactly by
enumerating every relabelling and checking it against every reachable state. Episodes start from a
uniformly random state and have lengths that do not depend on the state, so the starting
distribution is invariant too. Provided the renderers also treat relabelled entities alike (Section
5.1), any data the world generates, in any modality, is distributed identically under an
automorphism, so no unsupervised procedure can tell the true reading of the language from its
relabelled image. The best possible
alignment is correct **up to the group**.

### 4.2 Near-symmetries

A relabelling that almost commutes with the dynamics is a **near-symmetry**. It receives two scores,
both computed from the simulator before any model is trained, averaging over states $s$ with weights
$w(s)$ equal to the expected share of time the world spends in $s$ under the corpus's episode
lengths:

- the **violation rate**, the mean total variation between the true and relabelled transition
  distributions, $v(\sigma) = \sum_s w(s)\, \mathrm{TV}\big(P(\cdot \mid s),\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$,
  which measures how much relabelling and stepping disagree, on average over the states the world
  visits (the primary score); and
- the **symmetry cost**, the mean Kullback-Leibler divergence between them,
  $c(\sigma) = \sum_s w(s)\, \mathrm{KL}\big(P(\cdot \mid s) \,\|\, \sigma P(\cdot \mid \sigma^{-1}s)\big)$,
  which measures how much less likely the world's own trajectories become when relabelled (the
  secondary score), after the "catastrophic cost" of Xu & Kanan (2026).

A relabelling counts as a near-symmetry only if its symmetry cost is finite, that is, if it never
makes an event the world can produce impossible. Exchanging an object that breaks with one that
never does can have a low violation rate, because breaks are rare, but a single break settles which
is which, so it is not a near-symmetry.

An exact symmetry has $v = c = 0$. We predict that the lower a near-symmetry's violation rate, the
more often alignment confuses the entities it exchanges. The violation rate is in the spirit of
bisimulation metrics (Ferns, Panangaden & Precup, 2004), which also grade an exact equivalence by
differences between transition distributions, but it measures something different: how far a
relabelling of the whole world is from commuting with the dynamics, rather than how far two states
are from being equivalent.

### 4.3 Predictions

- **Exact symmetries are a coin toss across pairs.** A single alignment outputs one mapping, so an
  exact symmetry shows up across independently trained pairs, not within one. Interchangeable
  entities should be swapped in half of the pairs, and never partly confused within a pair. A swap is
  counted by the naming a pair ends with, whatever the margin of the search's own test. Because the
  streams share no episodes and names and appearances are drawn at random per pair, the 50% is
  guaranteed by the design for any method that doesn't see the truth: the swap rate tests that
  nothing leaks between the streams, and the tie in the method's own score (§7) is the substantive
  test. For the swap to be free, the alignment search covers every ordering of interchangeable
  entities; a search that broke ties by numbering would produce 50% from the numbering, not from the
  evidence, so a near-tie is settled by fitting both namings on equal footing and keeping the better.
- **Near-symmetries are confused in proportion to how nearly they hold.** Confusion is counted at
  two levels: within a pair (sentences decoded to the relabelled state) and across pairs (the share
  of pairs whose chosen mapping is the relabelled one). If the prediction is about the world rather
  than about particular entities, the same curve should serve places, agents and objects, and a
  symmetry broken through the dynamics alone as well as one broken through how often things
  happen. The levels are therefore matched on symmetry cost across kinds, and one place-mirror
  series keeps every word's frequency unchanged. An observer that knew the dynamics exactly would
  resolve every near-symmetry here from a training corpus; over the few episodes the method uses to
  choose between readings, the weakest give only about 6 nats of evidence. Confusion is therefore a
  measure of how the procedure uses limited evidence.
- **Breaking a symmetry removes its confusion and nothing else.** Above a registered violation rate,
  the confusion disappears and every other confusion is unchanged; below it, the broken symmetry
  behaves as a near-symmetry. Breaking a symmetry need not guarantee recovery (Syrota et al., 2026,
  Appendix C), so how much asymmetry is needed is itself measured.
- **Nothing else is confused.** Above a noise floor, measured on a world built to have no
  symmetries, every systematic confusion corresponds to a symmetry or near-symmetry.

### 4.4 Why existing results do not settle these predictions

The identifiability theorem of Syrota et al. (2026) assumes both models describe one data set, and
its symmetries preserve distances between data points. Here the models see different modalities
sharing only a world, and the symmetries are relabellings that commute with dynamics over time. The
theorem says nothing about near-symmetries; its one real-data example, the left-right flip of
faces, is a near-symmetry whose failure rate is neither predicted nor related to how nearly the flip
holds. The cross-modal result of Balestriero & LeCun (2026) covers joint-embedding objectives and a
continuous rotation, not next-step predictors and discrete relabellings.

## 5. Methods

### 5.1 Worlds

Each world is a small simulator of agents, objects and places with exact transition
probabilities. At each step one agent, chosen uniformly, acts: it moves to a neighbouring place,
takes an object at its place, drops what it holds, eats if hungry (at a feeding place, or an edible
object it holds) or waits. A fragile object breaks when dropped. After acting, the agent that acted
becomes hungry with probability 1/5, unless it has just eaten or is already hungry. Symmetries are explicit and switchable through habits (an agent
prefers moving to a place by a given weight) and object-specific rates.

**The main worlds** are built for the main conditions and share nothing with the pilot world, so
nothing the method was developed on can leak into them. The base world has four places on a ring
(the well, the meadow, the ford and the tower) with feeding at the well; two interchangeable agents;
and four objects (a jar that breaks when dropped, a pear that can be eaten, and a bead and a pin
with identical roles). It has 129,024 reachable states and exactly 8 automorphisms: every
combination of the agent swap, the place mirror through the well and the ford, and the bead-pin
swap. Each symmetry can be broken on its own by a single switch while the other two stay exact.
Derived worlds supply the near-symmetry ladder, the flow mirror (the place mirror broken by a drift
one way round the ring, leaving how often each place is visited exactly equal), the object ladder,
the interventions, a noise-floor world with no symmetries, and pairs of worlds that differ for the
overlap sweep (Section 6). A separately built **calibration world** (four places in a Y, three
objects) is used only to check the frozen method, and a **rehearsal world** (four places in a
diamond, four objects, built to the main worlds' size) only to check its cost and reach at that size.

**Renderer checks.** A symmetry of the simulator can be broken by a renderer, for example through
word forms of different lengths for interchangeable agents, or fixed screen positions. Every
symmetry of every main world is verified to survive both renderers before its prediction is
registered.

### 5.2 Data streams

Each pair draws two corpora from independently generated episodes with independent seeds and
lengths drawn uniformly from 20 to 60 steps, so that nothing about episode boundaries, lengths or
timing lines up between the streams. Each corpus has 50,000 episodes; 10% of episodes are held out
for scoring.

**Language.** Each event, and each change it causes, is rendered as a sentence in an invented
subject-object-verb language with case and tense endings; with probability 0.1 per step a
past-tense sentence recaps an earlier event. Every word for an agent, object, place or action is
generated at random per pair and kept only if it is at least three edits from the English words for
its meaning and at least two edits from each of the 20,000 most common English words; this check is
automated. Words are split into stems and endings, which the models read as tokens. Two sentences
from the pilot: *tofem ledol -af rizud -az* ("Tofem goes to the bush") and *tofem tevuv -ev kipon
-az* ("Tofem takes the stone").

**Grid video** (the main observation format). Each frame is a small grid of cells with yes/no
channels. Each place is a patch of cells, each agent and object is drawn as one cell in a channel of
its own appearance (an agent normal or hungry, a fragile object intact or broken), and a carried
object shares its carrier's cell. Where in its patch a thing is drawn is random, and nothing marks
which agent acted. Which channel draws which entity and which patch shows which place are assigned
at random for each pair, so interchangeable agents differ only by an arbitrary colour.

**State vectors** (a comparison format). Each frame lists every fact as a yes/no value, in an order
shuffled for each pair, with no labels. The gap between the two formats measures what perception
must discover.

### 5.3 Models

Both models are small transformers trained from scratch, with no pretrained weights or tokenisers.

- **Language model** (6 layers, width 256; about 6.5 million parameters, a quarter of them in a
  decoder used only in training). It predicts the next token. At each sentence end it also
  compresses its state into a 64-dimensional summary, which must predict the next 48 tokens on its
  own through the training-only decoder; this pushes the summary to hold the state of the world. It
  trains for a fixed 50,000 steps.
- **World model** (4 layers, width 128). It predicts the next frame one value at a time, so it gives
  the probability of a whole frame and can propose realistic ones (cf. Bruce et al., 2024; Schmidt &
  Jiang, 2024). In grid video, the cell in which a thing is drawn within its patch is random and
  carries nothing, so the world model is trained on frames redrawn from the facts found in each
  frame. Those facts (which channels draw things, which patches are places, which appearances belong
  together) are found from the grid stream's own statistics, with no labels. It trains for a fixed
  20,000 steps.

### 5.4 Alignment by decipherment

The language stream is read as a code for a hidden sequence of world states. No labels or paired
examples are used.

1. **The world's graph.** The world model decides which changes between world states are possible:
   from each state, every kind of change it gives more than a thousandth of that state's most likely
   change is kept.
2. **Candidate readings.** A reading assigns each word for a thing or place to an entity of the
   observation stream, covering every relabelling, including the world's symmetries, and readings in
   which one word names nothing observed or one observed thing has no word (needed when the worlds
   differ). Readings are ranked by agreement of raw word counts with frame statistics.
3. **Fitting.** Under a reading, each episode's history is inferred exactly, by forward-backward over
   the graph, and expectation-maximisation, with exact expected counts, learns how each kind of fact
   is put into words. The language model's sentence summaries are read through a summary model
   learned from the state; a sentence that arrives by a change also carries that change's own effect.
   Things of the same structural kind share how they are worded, and the language model's responses
   to swapped words supply a prior.
4. **Search.** The best-ranked reading is fitted, and each swap of two names leading to another
   highly ranked reading is tested by refitting with the swapped names' facts reset, against a control
   refitted the same way. A swap is kept or rejected only when its margin exceeds three standard
   errors; a closer call is settled by evidence, by fitting both readings on equal footing and keeping
   the better.
5. **Selection.** Each fit's **selection score** is its likelihood of 128 language episodes set aside
   from fitting (taken from the training split, never from the held-out episodes used for scoring).
   The reading the search ends with is kept. It is scored against the truth only afterwards.

**What is being tested.** The alignment is a hand-specified generative decipherment model that uses
the two trained networks as the source of the world's possible changes (the world model) and of
evidence (the language model's sentence summaries). Its readings are relabellings within each kind of entity, so it cannot
confuse an agent with a place; the question is which relabellings within a kind it makes. Its
conclusions are therefore about recovering meaning with this procedure and these models, and the
controls of Section 6.2 measure what each trained network contributes.

### 5.5 Scoring and diagnosis

Each held-out sentence is decoded to a world state and counts as correct only if every fact is
right. Accuracy is reported raw and up to the symmetry group (correct if the decoded state matches
any image of the true state under an automorphism), with full per-fact confusion matrices.

Because the true mapping is known, the selection score is also computed for the true reading, fitted
by the identical procedure. If the reading found scores better than the truth, the models encode
the world differently; if equally (within a bound fixed in the pre-registration; fits are
deterministic, so it is not a matter of seeds), the ambiguity is genuine, as predicted for exact
symmetries; if worse, the optimiser failed. Only the first two kinds of error count as evidence
about H3.

### 5.6 Freezing the method

The alignment method and its settings were developed on the pilot world and worlds derived from it,
and, for its cost and behaviour at the main worlds' size, on one rehearsal world built to that size,
which was therefore not used as an unseen check. It is checked on a newly built calibration world and
on a new rehearsal world, and frozen before any main condition runs. Every run records
its configuration, seeds and code commit and reproduces exactly from them, on the same kind of GPU
and software: the corpora, the trained models (training runs in a deterministic mode), the search
and the scores. GPU arithmetic that would otherwise vary between runs is made deterministic. A test
runs a small pair through the whole pipeline and compares a fingerprint of its results with one
recorded at registration, so any later change to the code can be shown to leave every result
unchanged.

## 6. Experimental design

### 6.1 Conditions

| Condition | Observation format | World(s) | Purpose |
|---|---|---|---|
| Exact symmetries | state vectors | base | H2; H3 swap rates |
| Near-symmetry ladder | grid video | mirror broken by a habit at 4 strengths (violation rates 1.2-20.7%) | H2; H3 graded prediction |
| Flow mirror | grid video | mirror broken through the dynamics alone at 3 strengths (1.2-14.5%), visit frequencies unchanged | H2; H3 graded prediction; the word-frequency rival |
| Object ladder | grid video | object swap broken at 3 strengths (1.1-11.9%) | H2; H3 graded prediction |
| Interventions | grid video | agent swap broken at 3 strengths (2.2-16.7%) | H2; H3 interventions and graded prediction |
| Noise floor | grid video | every entity told apart | H2; H3 noise floor |
| Overlap sweep | grid video | 4 levels, from identical worlds to worlds each lacking an event the other has | H4 |
| Richness ladder | grid video | identical worlds at 3 sizes, every symmetry kept | H4 |
| H1 checks | language only | base, scrambled, grammar-only | H1 |
| Scrambled-world control | grid video | scrambled world | H2 control |

The unit of analysis is an independent pair: one independently sampled corpus pair, one trained
model pair and its alignment. Each condition has at least 10 pairs. Power analyses in the
pre-registration set 132 pairs for the exact-symmetry swap rates and 15 per level of the ladder, the
flow mirror and the object ladder; the other conditions use the 10-pair floor, with tests chosen to
be able to reach significance at that size.

### 6.2 Controls

| Control | What it is | What it rules out |
|---|---|---|
| Co-occurrence alignment | The same decipherment on raw word and frame statistics, with no neural model | Success that needs no learned model |
| Lookup-table world model | The world model replaced by counts of the changes seen in the observation stream | Success that needs no learned model of perception |
| Scrambled world | The base world's entities and events, but every consequence drawn at a rate shared by all entities, matched to the base world's on average | Alignment from co-occurrence rather than causal structure |
| Grammar only | A base-world language stream with every word redrawn at random within its kind, keeping word frequencies and sentence frames | Apparent world knowledge that is syntax or formatting alone |
| Symmetry-free world | A world built to have no automorphisms | Sets the noise floor for H3 |
| Cipher of a language stream | A second language stream in the same vocabulary, every token substituted at random, deciphered against a trigram model of a plain stream | A same-modality reference: the same-kind-of-data case the 2026 proof covers, beside the cross-modal result |
| Identical worlds | Both streams from the same world, different episodes | Easiest point of the H4 sweep |

The cipher is deciphered by expectation-maximisation in the classic form (Knight et al., 2006)
rather than by the main method, because a cipher has no frames to be read against. The scrambled
world has every relabelling as a symmetry, so it is scored up to the base world's group, the same
measure as the condition it is compared with.

### 6.3 Measures for H1

- **State probes.** At every sentence end, a linear probe per fact reads the true state from the
  language model's last layer, fitted on training episodes and scored on held-out ones; two-layer
  probes are reported beside them.
- **Causal consequences.** A probe fitted on true labels can learn a rule itself: in the base world
  only the jar breaks, so the dropped object's word alone predicts the break. Consequences are
  therefore measured by the model's own predictions: after each held-out drop, whether the model
  predicts the "breaks" sentence exactly when the object broke.
- **Continuation test.** Adapting the compression and distinction metrics of Vafa et al. (2024) to
  random dynamics, scored as rates: prefixes that end in the same state should lead the model to
  the same next-sentence distribution, and prefixes that end in states with different dynamics to
  different ones.
- **Interventions** on hidden activations along probe directions (Li et al., 2023) are exploratory.

## 7. Analysis plan

All predictions, thresholds and tests are fixed in the pre-registration before any main condition
runs, following the pre-registration workshops at NeurIPS (2020 and 2021). In outline:

- **H1:** one-sided permutation tests across pairs, with a minimum difference of 10 points: state
  probes against the grammar-only control (every fact must pass), and consequences and the
  continuation test against the scrambled-world control.
- **H2:** accuracy up to symmetry against each control separately, with a minimum effect of 20
  points; Holm-corrected across the 15 conditions in which it is tested. A secondary test asks
  whether the learned world model beats the lookup table.
- **H3, exact symmetries:** each swap rate tested for equivalence to 50% (bounds 35-65%), which checks
  that nothing leaks a preference; and, as the substantive test, whether the true reading and its
  symmetric images tie in the method's own score (equivalence within ±0.3), read from the two namings'
  equal-footing fits.
- **H3, near-symmetries:** rank correlation between violation rate and confusion in the registered
  direction, pooled over every kind of near-symmetry; a falsification test of whether the kinds
  share one curve, whose limited resolution is stated in advance; and two checks against word
  frequency as the explanation: the flow mirror, where frequencies are equal, and the co-occurrence
  control's confusion.
- **H3, interventions:** above the registered violation rate (10%), the broken symmetry's swap rate
  falls below the exact-symmetry rate of 50%.
- **H3, nothing else:** every unpredicted confusion between same-kind entities is tested against a
  noise floor measured in a world with no symmetries.
- **H4:** at each level of divergence, shared-fact accuracy must be shown to stay above half the
  identical-world accuracy; across the richness ladder, the richer world must be shown to lose no
  more than 10 points of per-fact accuracy. Where the two worlds differ, each can make entities
  interchangeable that the other tells apart, so accuracy is scored up to the symmetries of both.
- **Exploratory:** a zero-pair geometric baseline (Wasserstein Procrustes after Schnaus et al., 2026)
  beside every H2 result; whether the selection score's margin predicts which readings to trust;
  whether per-fact knowledge in the language model predicts per-fact recovery; whether the direction
  of each exact symmetry's swap follows chance asymmetries in the corpora; where an exact symmetry's
  choice is made, by varying the data, training and search seeds one at a time; whether editing a
  corpus to reverse its chance asymmetry reverses the swap (an exact counterfactual, possible
  because every stage reproduces exactly); and the cipher on every near-symmetry world, as a
  same-modality comparison.

Full confusion matrices, the objective diagnostic, every control, both observation formats and null
results are reported.

## 8. Preliminary results

### 8.1 Pilot: state vectors

**Setting.** Two interchangeable agents, three objects (glass, stone, apple) and four places on a
path, with state-vector observations (45 yes/no facts per moment). The method was developed on two
corpus pairs, then frozen and run once on a third, untouched pair.

| Pair | Method | Lookup-table world model | Co-occurrence |
|---|---|---|---|
| 0 (development) | 64.7% | 61.9% | 0.8% |
| 1 (tuning) | 44.0% | 32.9% | 1.0% |
| 2 (confirmation) | 70.1% | 63.0% | 0.6% |
| Mean | 59.6% | 52.6% | 0.8% |

*Held-out sentences decoded to exactly the right world state, up to the agent swap. Chance is about
0.02%.*

The frozen method found the true word-to-entity matching on all three pairs, up to the predicted
agent swap. Without the language model's sentence summaries alignment falls to chance; the learned
world model adds 3-11 points over the lookup table. Accuracy varies with a standard deviation of
about 2.7 points between restarts of a pair and 13.8 points between pairs, so the independent pair
is the unit of analysis.

A variant of the pilot world with the place mirror strongly broken (a violation rate of about 25%;
its pairs are called the "lured" pairs) was used for further development; on a fresh pair of it, a later frozen version of the method again
selected the true reading (62.9% of held-out sentences exactly right).

### 8.2 Method development: grid video

On the same pilot-derived world rendered as grid video, an earlier frozen version of the grid
method was run once on each of two fresh pairs:

| Fresh pair | Method | Lookup-table world model | Co-occurrence |
|---|---|---|---|
| 3 | 80.5% | 74.7% | 0.2% |
| 4 | 77.4% | 72.1% | 0.03% |

*Held-out sentences exactly right, up to the agent swap.*

Both selected the true reading. Before freezing the final version, the method was confirmed with
pass rules fixed in advance: on a tuning pair (true reading selected; 61.0%), on a pair whose
observation world lacks one object (true reading selected, with the missing object's word left
unmatched; 62.4% on shared facts), and on state vectors (true reading selected, in its agent-swapped
form; 65.8%). That version's search could not be afforded at the main worlds' size, so the alignment
was rebuilt to infer exactly over the world's graph (Section 5.4). End to end, with no truth in the
method, it finds the true reading up to the world's exact symmetries on both grid tuning pairs (86.6%
and 86.4% of held-out sentences) and on a rehearsal world built to the main worlds' size (84.9%, every
fact read correctly at least 96% of the time, in a 53-minute search). It is checked on a newly built
calibration world before registration, as reported in the pre-registration.

### 8.3 Lessons that shaped the design

- **Matching representations directly fails in these worlds.** Aligning the two models' internal representations
  by their overall geometry, adversarially (in the style of vec2vec; Jha et al., 2025), by quadratic
  assignment (Schnaus et al., 2025) or by Wasserstein Procrustes (after Schnaus et al., 2026), stays
  at chance in these worlds. A single moment does not reveal which places are next to which, so
  many wrong mappings fit the static picture as well as the true one. What identifies the mapping
  is the dynamics, which decipherment uses directly.
- **Early signs that symmetries shape the errors.** These are a handful of observations, not a
  test, but they motivate one. In a pilot-derived world the method confused near-symmetries
  with violation rates of 3-5% and rejected those of 25% or more. On the calibration world, three
  of the six finalists were images of the true reading under the world's symmetries, and the search
  chose among them by fit quality alone.
- **Which naming a pair ends on can change its accuracy.** Under an exact symmetry the two namings are
  equally right, but the two finite samples can pair their statistics better one way: one tuning pair
  decodes 79.2% under one naming of its agents and 86.6% under the other, with selection scores only
  0.023 apart. Close calls are therefore settled by fitting both namings on equal footing and keeping
  the better, which leaves the swap rate at one half by design.
- **A small world needs little perception.** Where nearly every situation is seen, a lookup table
  of observed changes is almost as good a partner as a learned world model; the world model's
  contribution is tested properly only in richer worlds.

## 9. Expected outcomes and interpretation

Every outcome is informative; only the first supports the claim in full.

| Alignment (H2) | Symmetry match (H3) | Interpretation |
|---|---|---|
| Beats all baselines | Errors match symmetries and near-symmetries | With this alignment procedure, a form-only model's structure can be matched to a perceiving model's up to the world's symmetries in closed worlds; the identifiability limit is observed across modalities and for symmetries of dynamics, and graded for near-symmetries |
| Beats all baselines | Exact symmetries match; near-symmetry confusion doesn't track violation rate | The limit carries over for exact symmetries, but how nearly a symmetry holds doesn't predict its confusion; symmetry cost or properties of the models may explain it |
| Beats all baselines | Errors don't match | Residual ambiguity comes from the models rather than the world; the objective diagnostic shows where the representations diverge |
| Partial: some entity types align | Errors match within aligned types | Meaning is recovered for some kinds of entity; which kinds, and why, becomes the main finding |
| Beats all baselines, but the lookup table does as well | Tested as above | The language model aligns with the world, but a memorised table is as good a partner as a learned world model; a richer world is needed |
| Matches the co-occurrence baseline only | Not tested | Meaning is recoverable from raw statistics; the learned models add nothing at this scale |
| Fails | Not tested | If H1 holds, language models build world models in formats that don't line up with perception |

If H1 fails, the language model has not built a detectable world model at this scale, and alignment
results are interpreted with caution; the next step is a larger model or a richer world. The H4
curve, showing how fast alignment degrades as the two worlds diverge, is the most directly
practical output. At a distance, it bears on proposals for unsupervised translation of animal
communication, where overlap with the human world is unknown; this study's worlds are far too small
to say more than that.

## 10. Threats to validity and limitations

- **Leakage between streams.** Episodes for the two streams are generated independently, with
  random lengths and independent seeds.
- **Experimenter-supplied grounding.** Both renderers are designed. Grid video reduces this relative
  to state vectors; both are reported, and the gap is informative. In grid video the aligner reads
  frames through facts a general procedure finds from the stream's own statistics.
- **Structure supplied to the aligner.** Grouping each stream's units into kinds (words into
  classes; frame values into things, places and appearances) is done by general procedures with no
  pairing and no ground truth, but they assume the kinds of thing a world contains and that each
  sentence states one fact. These assumptions are reported.
- **An aligner that does the work.** Decipherment is itself a model of how words express facts. The
  co-occurrence and lookup-table controls run the identical procedure with the trained models
  removed.
- **Probes that mislead.** Addressed by combining linear and two-layer probes, consequences measured
  from the model's own predictions, and the continuation test.
- **Impossible candidate frames.** Proposals that break the structure found in the observation
  stream receive no weight, and the share of valid proposals is reported.
- **Method overfitting.** The method was tuned only on pilot-derived worlds, checked on a separate
  calibration world and frozen; the main conditions use new worlds.
- **Optimiser failure mistaken for model failure.** Addressed by the objective diagnostic.
- **Renderer-induced asymmetry.** Addressed by the renderer checks.
- **Lexical leakage.** No pretrained components are used, and every word form passes an automated
  distance check against English.

**Limitations.** The results apply to closed synthetic worlds at small scale; extending them to
natural language and perception is a separate argument. The alignment step sees both models, so the
experiment tests recovery of meaning, not its possession by a text-only system. Small worlds may
lack the richness that makes alignment possible at scale, so null results are weaker evidence than
positive ones. Further limits of this design:

- The "perception" is minimal. Grid video has a few patches of cells with one-hot channels, and the
  world model sees frames redrawn from the facts found in them, close to a state vector with the
  layout hidden.
- The alignment procedure is hand-built and assumes one fact per sentence and known kinds of entity;
  its results describe that procedure with these models, not unpaired alignment in general.
- The ladder and the object ladder break their symmetries in ways that also change word
  frequencies. Only the flow mirror keeps frequencies equal, so a graded result is attributed to the
  dynamics as far as the flow mirror shows grading and the co-occurrence control's curve rules out
  frequency elsewhere.
- Whether every kind of entity shares one curve is tested with coarse resolution: the study can
  detect one kind lying off the curve by a large factor, not small differences between kinds.
- The language model has no count-based replacement, so what it contributes is measured only by
  removing its summaries, not against a simpler language model.
- Partial overlap is tested only up to one missing object or kind of event per world, the size the
  method's readings admit.
- Corpus size is fixed. How much asymmetry alignment needs should depend on how much data it sees,
  so the registered 10% threshold holds for this corpus size only.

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
| 1. Pilot | Alignment beats the co-occurrence baseline; variance estimated | Complete |
| 2. Literature and novelty check (42 sources, each read beyond its abstract) | Design confirmed as novel, or adjusted | Complete (design adjusted) |
| 3. Worlds, streams, controls and pre-registration | Pre-registration published | In progress |
| 4. Train and align the main conditions and controls | H1 sanity check passes (otherwise scale up the model or world) | Planned |
| 5. Sweeps, analysis and publication | — | Planned |

| Resource | Estimate |
|---|---|
| Model pairs | 395 in the registered conditions (132 state-vector, 263 grid-video), plus 10 language-only models, 10 cipher pairs and two rehearsal pairs; later sweeps over corpus size and model size are not registered and run only as the remaining budget allows |
| Compute | About 1.4 GPU-hours per grid-video pair at the main worlds' size, measured end to end on the rehearsal world: about 35 minutes to train the two models, under 2 to build the world's graph and the language model's prior, and about 53 for the search (an undecided swap adds one fit of about 7 minutes). State-vector pairs: [TBD]. Roughly 200-500 GPU-hours for the registered conditions on a single GPU, within a budget of 2,000-3,000, leaving room for reruns and the registered fallback for a failed H1 check (a larger language model, about 4 more GPU-hours per pair). |
| People | One researcher full-time, with part-time input on alignment methods and philosophy of language |
| Outputs | Open-source simulator and renderers, the pre-registration, datasets, trained models, code and a paper, null results included |

**Data and code availability.** All code, configurations, corpus seeds, trained models and alignment
outputs will be released with the results, with a manifest of every pair's fingerprint (hashes of
its corpora, trained models, search outputs and scores). Every run can be regenerated from its
recorded configuration, seeds and code commit and checked against its fingerprint bit for bit.

**Use of AI tools.** AI tools assisted with code, analysis and drafting; the author takes full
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
- Goldwasser, Gruber, Kalai & Paradise (2023). [A theory of unsupervised translation motivated by understanding animal communication](https://arxiv.org/abs/2211.11081).
- Ferns, Panangaden & Precup (2004). [Metrics for finite Markov decision processes](https://arxiv.org/abs/1207.4114). *UAI 2004*.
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
