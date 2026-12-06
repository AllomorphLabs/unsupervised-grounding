# Proposed proposal edits: grid-video pilot (phase 3, steps 1 and 2)

*Each item says what the evidence is (experiment log entries 56-80) and what would change. Items
1, 2, 4, 7 and 8 were applied to [proposal.md](proposal.md) on 25 November; 5 and 6 stay open.*

## 1. Say how grid video is drawn, and what that does to symmetry

**Applied (25 November).**

**Evidence:** entries 56-57. The renderer draws each place as a patch of cells, each thing in a
random free cell of its patch, a carried object in its carrier's cell, and nothing that marks who
acted. Which colour draws which agent is assigned at random per pair.

**Edit:** in *Experimental design*, step 3, add one sentence: places are patches of the image,
things are drawn in random cells within them, and which appearance belongs to which entity is
assigned at random per pair, so interchangeable agents differ only by an arbitrary colour. In
*Renderer checks*, note that a random appearance per pair is how grid video keeps the agent
symmetry.

## 2. Replace "Structure supplied to the aligner" with what is now done

**Applied (25 November)**, for both formats: state vectors now have their own statistics-only
parser (entry 67), so no [TBD] is left. The assumptions the procedures build in are stated
(technical decision 24).

**Evidence:** entries 58-59. For grid video, the frames' structure (places, things, appearances,
carrying) and the words' kinds are found from each stream alone, with no hand-written parser and
no grammar rules. The general procedures assume only that a frame is a grid of cells with
channels, and that tokens come in sequences.

**Edit:** rewrite the threat to say the grouping is now a general procedure for grid video, which
is the main condition, and that the structure found is checked against the hidden key only after
the fact. Keep the [TBD] only for state vectors (item 3).

## 3. Decide what to do about the state-vector comparison condition

**Evidence:** decision 21. A shuffled vector of facts has no cells or patches, so the general
procedure can't find places in it; state vectors still use the pilot's hand-written parser.

**Decided (25 November):** (b), a statistics-only parser for state vectors. The options as they
were put:
- (a) Keep state vectors, and accept the hand-written parser there as a declared limitation of the
  comparison condition only.
- (b) Keep state vectors, and build a statistics-only parser for them before pre-registration
  (more work; places would have to come from which values change together).
- (c) Replace the comparison condition with a "symbolic grid": the same grid geometry, one cell
  per thing per place and no randomness in cell choice. The same general procedure then applies
  to both conditions, and the gap between them measures what picture-like randomness costs.

(The recommendation was (c); (b) was chosen, which keeps the proposal's comparison condition as
written.)

## 4. Add impossible candidate frames to the threats to validity

**Applied (25 November).**

**Evidence:** entry 62. The grid frame model's own rollouts drift into impossible frames: only 14%
of 40-step rollouts stay valid throughout, against 99.6% valid single samples for the pilot's
state-vector model.

**Edit:** under *Threats to validity*, add: "A frame model can propose impossible frames. The
aligner gives no weight to candidates that break the structure found in the frame stream itself
(a thing drawn twice), and the share of valid samples is reported for every frame model."

## 5. Flag the open problem: learning to read hunger without an actor mark

**Evidence:** entry 63. The summaries hold hunger (97% in a two-way test), and with an oracle
summary model the grid pipeline decodes 64% of frames exactly right under the true matching. But
the fit learns its summary model from its own paths, and words alone don't anchor hunger, so it
never learns to read it (hunger stays at about 72%).

**Further evidence:** entry 65: on the search's own measure, a matching with all three object
words wrong beats the truth (17.10 against 17.00), so the search can't succeed until this is
fixed. Entry 66: marking who acted in the pictures doesn't help, so the missing mark isn't the
cause.

**Decided (25 November):** grid video stays unmarked; the fix comes from inside the method.

**Progress (entries 69-76):** split moves teach the summary model both agents' hunger with no
pairing, under the true matching; the full search is being tested. Still no design edit.

**Edit:** none to the design yet. This is a method problem to fix before the method is frozen on
the cipher control (phase 4). It should be listed among the open questions until it is solved.

## 6. Compute

**Evidence:** entries 60 and 64. A full-scale grid fit takes about 31 minutes against about 13
for state vectors, and the search now screens 24 matchings before fitting the finalists.

**Edit:** none yet. Revisit the compute estimate in *Work plan and resources* once the method is
settled, since the per-pair cost of alignment has roughly doubled.

## 7. Count near-symmetry confusions across pairs, not only within them

**Evidence:** entries 71 and 75. On pilot state vectors with nothing hand-written, the selected
matching was the places' mirror image: the path is symmetric end to end except for feeding at the
bush. That is a near-symmetry confused at the level of the whole pair, which the proposal's H3
analysis only covered within pairs.

**Applied (25 November):** *Meaning up to symmetry* says a near-symmetry can be confused within a
pair or across pairs, and that both are counted, the second like a swap rate; the H3
near-symmetry test measures confusion at both levels.

## 8. The objective diagnostic must compare equal fits

**Evidence:** entries 71 and 75. Without split moves the mirrored matching fitted better than the
right one (19.13 against 18.97-19.00); with them, the right one fitted better (19.21 against
18.81). Which of two fits scores higher can reflect where each fit settled, not the mappings.

**Applied (25 November):** step 7 (*Diagnose*) says both mappings are fitted by the same
procedure with the same restarts.

## 9. The cipher control, and what the method is tuned on

**Evidence:** technical decision 27 (decided with Shane, 27 November). The proposal's cipher control
was written for representation alignment. Under decipherment, a language is read against the world
model's frames, and a ciphered language stream has none.

**Applied (27 November):** the cipher row, *Freezing the method*, the overfitting threat and the
work plan's phase 4 now say the method is tuned on pilot-derived worlds; the cipher row describes
its decipherment. CLAUDE.md updated to match.

**Proposed:**
- *Controls* table, cipher row: keep "word-for-word substitution of a second corpus in the same
  language over the same world". Add that it is deciphered by classic substitution decipherment
  (Knight et al., 2006) against its own language model trained from scratch, and that it is the
  same-kind-of-data case the 2026 proof covers. It is the reference point against which the
  cross-modal result is compared.
- *Freezing the method* says the method "is tuned on the cipher control". That no longer holds: the
  frame-based decipherment was tuned on the pilot world and pilot-derived worlds, as technical
  decision 4 allows, and the cipher uses a different, simpler decipherment. Proposed wording: "The
  alignment method and its hyperparameters are tuned on pilot-derived worlds, then checked on a
  separate calibration world, used for nothing else. They are then frozen before any main
  condition runs." The cipher is tuned only for its own decipherment.
- *Threats*, alignment-method overfitting: the same change.

## 10. Main worlds are new worlds, not pilot variants

**Evidence:** technical decision 28 (decided with Shane, 27 November). The lured world (experiment
log, entry 84) is the pilot world with one added rule, and was used for tuning and confirmation.

**Applied (27 November):** step 1 (*Build the world*) says so.

**Proposed:** where the proposal describes the main worlds, say that they are new worlds (other
places, objects or rules), not variants of the pilot world, and that results in pilot-derived
worlds are reported as method development, not as evidence for the hypotheses.

## 11. Grid video's world model predicts the facts found in each frame, not the drawing

**Applied (28 November):** accepted by Shane; the redrawn frames replace the raw-frame grid
method (technical decision 29). Step 4 and the experimenter-supplied-grounding threat say so.

**Evidence:** entries 89-98. The grid aligner already reads every frame as the facts it finds
from the frame stream alone (places, things, appearances, carrying, a thing gone): the summary
model, the split moves and the decoding all use them. Only the world model and the particle
filter work on whole drawings, and a drawing also says which cell of its patch each thing landed
in, which the renderer picks at random. One world state has about seven drawings in pair 1's
frames. Started from the truth, the method's fit is best by its own score and decodes 54% exact
(entry 96); from a blank start, every change to the search tried so far stays trapped.

**Change:** before the world model is trained, each frame is redrawn from its facts alone: each
thing in a fixed cell of its place, in the colour it was drawn in, a carried object in its
carrier's cell (units.canonical_frames). The redrawn stream has the same facts as the original,
checked frame by frame, and one drawing per set of facts. The world model is trained on it and the
search runs on it unchanged. Nothing comes from the language stream, the truth or a pairing.

**What it changes in the proposal:**
- Step 4 says the world model "predicts the next frame". It would say that for grid video it
  predicts the next frame as redrawn from the facts found in it, and why.
- *Experimenter-supplied grounding* says grid video reduces it relative to state vectors and
  that the gap between the formats is informative. Grid video would then rest more openly on the
  general procedure that finds a frame's facts (a grid of cells with channels; a thing drawn as
  one lit value; places as separate patches). The gap between the formats would mostly measure
  what that procedure must discover, and the threat should say so.
- The renderer checks are unaffected: the fixed cell of each thing follows from its colour,
  which is assigned at random per pair, so the redrawing keeps the agent symmetry.

## 12. Exact inference for each object

**Applied (28 November):** accepted by Shane (technical decision 30).

**Evidence:** experiment log, entries 101-106. The particle filter reads an episode forwards and
weighs only the frames the world model samples; at a drop it often hands the object to the other
agent, and an object lying unseen between being dropped and taken is otherwise a guess. Given the
fit's decode, re-inferring each object's whole history exactly lifts grid pair 1 from 72.6% to
78.7% exact and pair 2 from 30.6% to 43.9% under the true matching, and training on those
histories takes pair 2 to about 51%.

**Edit:** in *Align, by decipherment*, a bullet after "weigh each proposed history": each
object's history is then inferred exactly, given the rest of each decoded moment, with the
learned world model's probability of each change. The lookup-table control is unaffected: the
exact inference uses the learned world model, not counted transitions.


## 13. Credit the continuation test to Vafa et al. (2024)

**Applied (30 November):** accepted by Shane.

**Evidence:** the literature review's tier 2 reading of Vafa et al. (2024) (source 13, report in
`literature/reports/13-vafa-2024.md`, quotes verbatim). Their *compression* metric checks that two
prefixes reaching the same true state accept the same continuations; their *distinction* metric
checks that two different states differ on the continuations that truly tell them apart. That is
the proposal's continuation test: "how often the language model's predicted continuations tell
apart world states that differ, and fail to tell apart states that are the same". The proposal
cites the paper only for probes that mislead (*Threats*), and presents the continuation test as its
own addition (*Analysis plan*, *Relation to prior work*). Their metrics need a deterministic world
whose states and language can be queried ("Our primary limitation is the focus on DFAs") and
accept or reject continuations at a probability threshold.

**Edit:**
- *Analysis plan*, the H1 bullet: after "The continuation test measures how often … states that
  are the same", add: "It adapts the compression and distinction metrics of Vafa et al. (2024),
  which assume a deterministic world, to a world with random dynamics, scored as rates rather than
  at a threshold."
- *Relation to prior work*, the world-representations row: "checks H1 with a continuation test"
  becomes "checks H1 with a continuation test adapted from Vafa et al. (2024)".

Nothing else changes: the test, its controls and H1's falsification criterion stay as they are.
The Word version would need the same two changes.

## 14. Tighten the wording of eight background citations

**Applied (30 November):** accepted by Shane.

**Evidence:** citation checks of every source the proposal cites in its background and related-work
sections, against each source's verbatim text (`literature/citations/`). None of the citations is
wrong, but several overstate or loosely gloss what the source shows. Huh et al. (2024), Bender &
Koller's main claim and You et al. (2026) are supported as written and need no change.

**Edit** (each item stands alone, so any can be taken without the others):

1. *The world-model hypothesis* (Li et al., 2023). "it developed an internal board representation
   that could be edited to change its predictions" becomes "it developed an internal board
   representation, read out by nonlinear probes, that could be edited to change its predictions".
   The probes that worked were two-layer; linear probes mostly failed.
2. *The Platonic Representation Hypothesis* (Gröger et al., 2026). "Once similarity measures are
   calibrated for model scale" becomes "Once similarity measures are calibrated for model width and
   depth". Optionally add after the sentence: "The authors present this as refining the hypothesis
   rather than refuting it."
3. *The form-versus-meaning objection* (Piantadosi & Hill, 2022). "conceptual role, the relations
   between words" becomes "conceptual role, the relations between a system's internal
   representations".
4. *The structuralist limit* (Newman, 1928). "Newman (1928) observed that pure structure is nearly
   empty unless its relations are fixed. Where they are fixed, structure still determines its
   referents only up to isomorphism" becomes "Newman (1928) observed that knowing only that some
   relations have a given structure tells you nothing beyond how many things there are. Even where
   the relations are fixed, structure determines its referents only up to isomorphism, the standard
   reading of his definition of sameness of structure". The second point is a gloss; Newman never
   uses the word "isomorphism".
5. *Relation to prior work*, world-representations row. "Models trained on form encode world state,
   found with supervised probes; probes can over- or under-report it" becomes "Models trained on
   form encode world state, found with supervised probes; a linear probe can miss what a nonlinear
   one finds (Li et al., 2023; Li, Nye & Andreas, 2021), and a probe can report structure it learned
   itself (Jin & Rinard, 2024)". Under-reporting is shown by Li et al. (2023) and Li, Nye & Andreas
   (2021); over-reporting only by Jin & Rinard (2024). Li, Nye & Andreas study pretrained, fine-tuned
   models.
6. *Relation to prior work*, representational-convergence row: no change needed beyond item 2.
7. *Relation to prior work*, unsupervised-translation row. "Works when spaces are near-isomorphic;
   fails when they are not" becomes "Works without parallel data between related languages and
   comparable corpora; fails for distant languages, mismatched domains or different embedding
   methods, where the spaces are less alike in shape (Søgaard, Ruder & Vulić, 2018)". Only Søgaard et
   al. show failure, and they measure similarity of shape spectrally, not as isomorphism; Conneau,
   Lample and Artetxe state no such condition. (Artetxe et al. also seed their mapping with an
   automatically generated list of numerals.)
8. *Relation to prior work*, meaning-from-form row. "Argument and evidence on whether text-only
   models acquire meaning" becomes "Arguments (Bender & Koller; Piantadosi & Hill) and evidence
   (Abdou et al.; Patel & Pavlick) on whether text-only models acquire meaning; the evidence maps
   models to grounded spaces using paired examples". Abdou et al. fit a linear map on paired colour
   terms; Patel & Pavlick use about 20 paired examples in context.
9. *Relation to prior work*, structural-realism row. "Structure determines its referents only up to
   isomorphism" becomes "Pure structure says nothing beyond how many things there are; with the
   relations fixed, it determines referents only up to isomorphism".

The Word version would need the same changes.

## 15. The exact-symmetry conditions need about twice the pairs

**Applied (30 November):** accepted by Shane, option (a): 35-65% at about 100 pairs.

**Evidence:** the equivalence-testing notes (`literature/methods/`), with three independent exact
calculations that agree. The proposal's *Analysis plan* says: "showing a swap rate within roughly
35–65% of the expected 50% takes about 30–50 independent pairs per condition." For an exact
binomial equivalence test (two one-sided tests at α = 0.05, the test the proposal already names),
with the true rate at 50%, a 35-65% margin needs **100 pairs for 80% power** (126 for 90%). At 30
pairs the test can't declare equivalence at all; at 50 its power is about 33%. A 30-70% margin needs
57 pairs for 80% power. The 30-50 figure matches a ±15% confidence interval, which is a different
target.

**Edit** (Shane to choose the option):
- *Analysis plan*, sample size: "showing a swap rate within roughly 35–65% of the expected 50% takes
  about 30–50 independent pairs per condition" becomes either
  - **(a)** "showing a swap rate within 35–65% of the expected 50% takes about 100 independent pairs
    per condition, for 80% power with exact binomial tests"; or
  - **(b)** "showing a swap rate within 30–70% of the expected 50% takes about 60 independent pairs
    per condition, for 80% power with exact binomial tests".
- The next sentence ("These conditions use small, cheap worlds to keep the added compute modest")
  stays; the compute section may need its estimate for these conditions revisited.

The exact numbers, the margin's justification and any correction across symmetries are fixed in the
pre-registration. The Word version would need the same change.

## 16. Say what classic decipherment assumes is known

**Applied (30 November):** accepted by Shane.

**Evidence:** citation checks of Knight et al. (2006), Snyder, Barzilay & Knight (2010) and Ravi &
Knight (2011) against their verbatim text (`literature/citations/`). All three are correctly cited
as reading ciphers, lost scripts and foreign text by fitting a model of the hidden source, with no
parallel data. But each assumes a model of a known source language: an English language model
(Knight et al.; Ravi & Knight), and for Ugaritic a known related language (Hebrew), a hand-annotated
lexicon and hand-set character priors (Snyder et al.). Their tests are small (Ravi & Knight: corpora
of 163 and 411 word types). None of them matches sentences to records of the world; that half of the
row comes from Liang, Jordan & Klein (2009).

**Edit:** *Relation to prior work*, decipherment row, the summary cell: "Ciphers, lost scripts and
foreign text can be read by fitting a model of the hidden source; sentences can be matched to records
of the world they describe" becomes "Ciphers, lost scripts and foreign text can be read by fitting a
model of the hidden source, given a model of a known source language; sentences can be matched to
records of the world they describe (Liang, Jordan & Klein, 2009)". The third column already says how
the project differs: its hidden source is proposed by a separately trained perceiving model.

The Word version would need the same change.

## 17. A cross-modal identifiability result, and two precedents for structured confusions

**Applied (30 November):** accepted by Shane. Also applied to the "Different modalities" bullet of *What is already proven* and to *What is new*, and to CLAUDE.md and the project page.

**Evidence:** the final novelty sweep (`literature/searches/`) and a close reading of Balestriero &
LeCun (2026) (`literature/reports/34-balestriero-lecun-2026.md`, quotes verbatim).
- **Balestriero & LeCun (2026)** prove that joint-embedding models (JEPAs) trained separately on
  different modalities learn "the same representation up to one rotation whenever their positive
  pairs are two observations of one scene". No cross-modal pairs are needed in the theorem. So a
  cross-modal version of the identifiability limit now exists, which the proposal's "proven for two
  models of the same data" no longer fully describes. It doesn't cover the project: it needs a
  joint-embedding objective (next-token prediction is "a prediction to test rather than a
  corollary"), it identifies representations up to a continuous rotation, not a world's discrete
  symmetries, and it says nothing about which items get confused, near-symmetries or partial overlap.
- **Roads & Love (2020)** align conceptual systems across modalities without pairs and report
  structured "sensible mistakes"; when all concepts are equally similar there is "no way to map
  concepts in one system to another". **Pickett et al. (2024)** learn letters from images with no
  labels and note after the fact that "there is nothing to break the symmetry between l and h". Both
  observe confusions that follow structure; neither predicts them in advance or grades them.

**Edit:**
- *Summary*, after "demonstrated on static stimuli (Xu & Kanan, 2026)": add "; for joint-embedding
  models trained on different modalities, a related result identifies their representations up to a
  rotation (Balestriero & LeCun, 2026)". The next sentence becomes "Our setting lies outside these
  results: the two models are next-step predictors that learn from different modalities sharing a
  world but no data, and the symmetries are the world's discrete automorphisms, coming from its
  dynamics rather than the geometry of a data set."
- *Background*, the "Identifiability up to symmetry" paragraph, at the end: add "Across modalities,
  Balestriero & LeCun (2026) prove that joint-embedding models trained separately on observations of
  one world agree up to a rotation. Earlier, unpaired alignment of conceptual systems was observed to
  make structured, \"sensible\" mistakes (Roads & Love, 2020), and an unsupervised letter learner to
  confuse letters of near-equal frequency (Pickett et al., 2024), but neither predicted which."
- *Relation to prior work*, identifiability row: add Balestriero & LeCun (2026) to the sources, and
  to its "what it shows" cell: "; for joint-embedding models, across modalities, up to a rotation".
- *References*: add the three papers.

CLAUDE.md ("The question in one paragraph"), the README and the website use the same "for two
models of the same data" framing and would need the same qualification; so would the Word version.

## 18. Where the exact-symmetry test runs

**Applied (30 November):** accepted by Shane (technical decision 31).

**Evidence:** a grid-video pair costs about 13.5 GPU-hours, a state-vector pair about 1.6; 100 grid pairs would take about half the compute budget.

**Edit:** *Analysis plan*, sample size: "These conditions use small, cheap worlds to keep the added compute modest" becomes "This test runs on state vectors in a small world built for it, to keep the added compute modest. Across words and pictures, the same prediction is tested by pooling the swap rate over the grid-video pairs of the other conditions, in every world where the symmetry holds in both renderings, after checking that the rate doesn't differ between those worlds."


## 19. Zero-pair alignment fails on real modalities: a new result that sharpens the case for H2

**Applied (1 December):** accepted by Shane.

**Evidence:** Balestriero & LeCun (2026b), "Platonic Reasoning: Open-World Multimodal Reasoning
Without Training on Paired Data", arXiv 2611.41696 (30 November 2026), read in full
(`literature/reports/37-balestriero-lecun-2026b.md`, quotes verbatim).
- The sequel to the 2026 paper the proposal cites. A frozen encoder of one modality caps how well
  any encoder of another can align with it ("however it is trained and on however many pairs"), and
  one linear map fitted on as few as 10 pairs then aligns the two.
- Every result uses pairs. Their limitations: "A few pairs are needed. Without any pair,
  distribution matching alone barely aligns the unlabeled samples of the two modalities. Retrieval
  R@1 reaches .012 to .017 on COCO photographs and at most .003 in every other domain." The
  distribution matching they use is Schnaus et al. (2026), which the proposal's related-work table
  cites as matching real embeddings "with few or no pairs".
- The ambiguity they treat is continuous: with fewer pairs than dimensions, "the pairs determine the
  rotation only on their span". Nothing on discrete symmetries or which items get confused.
- Their Theorem 1(ii) splits misalignment into each side's nuisance and the world both see, and when
  one modality "only sees part of the world ... the ceiling drops through b": the
  representation-level counterpart of H4's scoring on shared facts.

**Why it matters:** it is a fresh, direct statement that zero-pair alignment of real modalities
barely works with current methods, which makes H2 (alignment with no paired data) a more pointed
question, and the project's zero-pair results in controlled worlds more informative. It also
qualifies the proposal's "with few or no pairs". H3 and the novelty claim are unchanged.

**Edit:**
- *Background*, "Identifiability up to symmetry", after "agree up to a rotation.": add "A sequel
  (Balestriero & LeCun, 2026b) shows that one linear map fitted on as few as ten pairs then aligns
  real modalities, but reports that with no pairs, distribution matching \"barely aligns\" them."
- *Relation to prior work*, the blind vision-language matching row, "what it shows" cell: "Real
  vision and language embeddings can often be matched with few pairs, and when matching works can
  be predicted from geometry; with none, distribution matching barely aligns real modalities
  (Balestriero & LeCun, 2026b)". Add Balestriero & LeCun (2026b) to the row's sources.
- *The pilot changed the method*, after "for the reason given above.": add "Balestriero & LeCun
  (2026b) report the same for real modalities with no pairs."
- *References*: add Balestriero & LeCun (2026b).

The Word version would need the same changes; CLAUDE.md, the README and the website don't mention the
blind-matching claim and need nothing.

## 20. Exact symmetries: what the swap rate tests, how a swap is counted, and how a tie is settled

**Accepted by Shane (6 December)**, the recommended option: ties settled by evidence (equal-footing
cold fits of both namings), so decision 56's coin is replaced and §4.3 stands. **Applied (6 December)**
to [proposal.md](proposal.md): §4.3's first bullet and §7's exact-symmetry bullet.

**Evidence:** experiment log, entries 130 and 134.
- The two streams come from independent episodes, and each pair draws its agents' colours (grid
  channels), its places' positions and its invented word forms at random. Under an exact symmetry
  nothing observable depends on which agent's word goes with which agent's colour, so the data under
  the true naming and under the swapped one are equally likely, and any procedure that never sees the
  truth ends on the true naming with probability exactly one half. The 50% swap rate therefore
  follows from the design: no lean of the method can bias it, and what the test can detect is
  information leaking between the streams (as §7 already says: "which checks that nothing leaks a
  preference").
- The method's own test of an exact symmetry is fragile at the main worlds' size: coin and bell were
  rejected at 12 standard errors in one run and undecided (0.8 and 2) in a run that differed from it
  only by rounding. Whether a swap's test was decided says little.
- Which labelling a pair ends on changes its accuracy: tuning pair 1 decodes 79.2% under one naming of
  its agents and 86.6% under the other (held-out score 0.023 apart, inside the margin), because the
  two finite samples pair their statistics better one way. The method settles such near-ties with a
  coin (decision 56), which keeps the rate at 50% but makes the 50% come from the coin.
- §4.3 says "a search that broke ties by numbering would produce 50% from the numbering, not from the
  evidence". A coin is not numbering, but it isn't evidence either.

**Edits:**
- *§4.3, first bullet,* after "never partly confused within a pair": add "A swap is counted by the
  naming a pair ends with, whatever the margin of the search's test. Because the streams share no
  episodes and names and appearances are drawn at random per pair, the 50% is guaranteed by the
  design for any method that doesn't see the truth; the swap rate tests that nothing leaks between
  the streams, and the tie in the method's own score (§7) is the substantive test."
- *§4.3, same bullet,* "a search that broke ties by numbering would produce 50% from the numbering,
  not from the evidence" stays, and the method is changed to match it (decision 56, to be revised):
  when a swap's test is undecided, both namings are fitted from cold on equal footing and the one with
  the higher held-out score is kept. That settles the tie by evidence, keeps the rate at 50% for exact
  symmetries by the argument above, chooses the better-fitting naming (pair 1: 86.6% rather than
  79.2%), and measures for every pair the score difference that §7's tie test (±0.3) needs. It costs
  one cold fit per undecided swap (about 7 minutes on a main world).
- *§7, H3 exact symmetries:* unchanged; add that the score tie is read from those two fits.

The Word version would need the same changes.

## 21. The proposal and the pre-registration describe the exact method

**Applied (6 December)**, authorised by Shane.

**Evidence:** experiment log, entries 126-134. The particle-filter decipherment frozen as v2 could not
search a main-sized world, and was replaced by exact inference over the world's graph, with exact EM,
an event-aware summary, swap tests by refits with a margin, and near-ties settled by equal-footing fits
(edit 20). End to end it finds the true reading up to symmetry on both tuning pairs and on the
rehearsal world, whose search takes 53 minutes.

**Changes made:**
- *Proposal §5.4* describes the exact method (the world's graph from the world model, candidate
  readings, exact fitting, the search, selection); *§5.5* fixes the tie bound in the pre-registration,
  since fits are deterministic and seeds no longer set it; *§5.6* says the method was also developed on
  one rehearsal world at the main worlds' size, so a new calibration world and a new rehearsal world
  check it; *§8* adds the exact method's results and replaces the two-seed lesson; the compute row
  gives the measured cost (about 1.4 GPU-hours per main-size grid pair; 200-500 GPU-hours in all).
- *Pre-registration:* §5.3 counts a swap by the reading a pair ends with, reads (a″)'s tie from
  deterministic equal-footing fits (its ±0.3 bound to be re-derived), and redefines the screen for the
  search; §4.2-4.3 and §5.7 drop finalists and search seeds; §5.6's fallback cost is re-estimated; §6
  is rewritten for the exact method, with the earlier version's confirmations kept as history and new
  calibration and rehearsal worlds marked [TBD].

**Still open, before registration:** the exact method on state vectors (never run), the controls'
configurations for it, the tie bound's justification, fresh-pair confirmation, the new calibration
and rehearsal worlds, and the configs' hashes once frozen.

The Word version of the proposal would need the same changes as §5.4-5.6, §8 and the compute row.
