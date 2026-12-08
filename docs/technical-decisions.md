# Technical decisions

Engineering choices the [proposal](proposal.md) leaves open. Where the two disagree, the proposal wins.

Status is **Decided** (code follows it), **Proposed** (current plan, not yet confirmed), **Open**, or **Withdrawn** (belonged to a method since replaced; kept for the record). When a decision changes, edit its entry; git keeps the history.

| # | Decision | Status |
|---|---|---|
| 1 | Python 3.15, PyTorch, uv | Decided |
| 2 | Morpheme-level tokens | Decided |
| 3 | `wordfreq` for the common-English word list | Decided |
| 4 | Tuning on the pilot world is allowed | Decided |
| 5 | One installable package, `grounding` | Decided |
| 6 | Proposal rules enforced in code and tests | Decided |
| 7 | English glosses drafted with WordNet; stems and inflected forms both checked | Decided |
| 8 | Exact transition tables, with no built-in asymmetry | Decided |
| 9 | Near-symmetries scored on the states the data visits, with one pre-registered main measure | Decided |
| 10 | Pilot grammar: SOV, case and tense suffixes, every change said | Decided |
| 11 | Nothing about entity order can bias the swap rate | Decided |
| 12 | Corpus pairs: episode lengths, the actor mark and hidden ground truth | Decided |
| 13 | Pilot models: a small causal transformer for each stream | Decided |
| 14 | Pilot alignment: on world states, judged by the target stream's dynamics | Decided |
| 15 | A medium language model for the pilot | Decided |
| 16 | Why alignment must use the world's dynamics | Decided |
| 17 | A predictive-state head on the language model | Decided |
| 18 | The frame model predicts whole next frames | Decided |
| 19 | Alignment by decipherment on the two trained models | Decided |
| 20 | Grid video: patches for places, one cell per thing, random cells within a patch | Decided |
| 21 | Frame structure and word kinds found from each stream alone | Decided |
| 22 | The matching search covers every order, with screening | Withdrawn |
| 23 | The summary model can learn facts the fit's own paths can't teach it (split moves) | Withdrawn |
| 24 | What the method assumes, and which pairs are spent on tuning | Decided |
| 25 | GPU memory: allocator setting for long runs | Withdrawn |
| 26 | The symmetry-free world: agents, places and objects all told apart | Decided |
| 27 | The cipher control: a literal cipher of a second language stream, deciphered against a trigram model | Decided |
| 28 | Worlds derived from the pilot world count as the pilot world | Decided |
| 29 | Grid video's world model and filter work on frames redrawn from their facts | Decided |
| 30 | Exact inference for each object, given the rest of the frame | Decided |
| 31 | Exact-symmetry test on state vectors, with a pooled grid swap rate | Decided |
| 32 | A cheaper grid search before the method is re-frozen | Withdrawn |
| 33 | The main worlds: one new base world with switchable symmetries | Decided |
| 34 | Pre-registration on OSF, with outside feedback sought separately | Decided |
| 35 | Spare words: matchings with one more or one fewer thing-word than things | Decided |
| 36 | The language model trains for a fixed 50,000 steps, not a time limit | Decided |
| 37 | The two leading finalists are fitted again from a second seed | Withdrawn |
| 38 | The scrambled world: every consequence drawn at a rate shared by all entities | Decided |
| 39 | Grammar only: every word redrawn at random, keeping kinds, frequencies and frames | Decided |
| 40 | How H1's probes and continuation test are run | Decided |
| 41 | Main conditions derive each pair's seed from the condition's name | Decided |
| 42 | Near-symmetries of three kinds and two mechanisms, matched on symmetry cost | Decided |
| 43 | A near-symmetry must have finite symmetry cost | Decided |
| 44 | A rehearsal world checks the frozen method at main size | Decided |
| 45 | Overlap pairs are scored up to both worlds' symmetries | Decided |
| 46 | Models train in deterministic mode | Decided |
| 47 | The language model's training step is graphed | Decided |
| 48 | Training batches are packed, not padded | Decided |
| 49 | The split step's cost on the main worlds | Withdrawn |
| 50 | A cold fit learns each position's background/fact mixture | Decided |
| 51 | Kind tying is decided on informed tables, from the matching's own ties | Decided |
| 52 | A fit runs as one process through its stages | Decided |
| 53 | The exact engine lives in the package, proven identical to its prototype | Decided |
| 54 | The matching search resolves count mismatch's near-ties as swaps, on equal footing | Decided |
| 55 | Every word position is read | Decided |
| 56 | The held-out score chooses between matchings only, by a margin; the schedule is fixed | Decided |
| 57 | The exact engine's speed-ups: exact ones by default, the sampler and fused kernels tested like method changes | Decided |
| 58 | A sentence arriving by a change reads that change's own effect on the summary | Decided |
| 59 | Exact EM: the word tables and event effects from expected sums, not sampled histories | Decided |
| 60 | Training speed-ups: compiled, graphed, packed summary decoder; the frame model alongside | Decided |
| 61 | A new calibration world and a new rehearsal world; the exact method's controls and state vectors | Decided |
| 62 | The registered analyses as code, before any main condition runs; the conditions' configs | Decided |
| 63 | The rules left open in the pre-registration: the H2 margin, the checks' pass rules, how swaps are counted, the noise floor, overlap level 3, H1's consequence gain | Decided |

## 1. Python 3.15, PyTorch, uv

uv manages the environment, and the Python version is pinned in `.python-version` and `pyproject.toml`. The proposal's starting codebases (Othello-GPT, MUSE, vec2vec) are PyTorch, and torch, numpy and regex all publish Python 3.15 wheels, including for Windows.

- The torch wheels on PyPI for Windows are CPU-only. GPU training needs the CUDA build from PyTorch's package index, added as a uv index when first needed.
- Tests and examples use tiny configurations that run in seconds.

## 2. Morpheme-level tokens

We write the language, so the renderer knows where every stem and suffix begins and ends. It outputs morphemes with boundaries marked, and each morpheme becomes one token: `sorrun-ek` ("go" + past) → `[sorrun] [-ek]`. Nothing is learned, so the rule against pretrained tokenisers is met trivially.

- **Not whole words:** `sorrun-ek` and `sorrun-ai` would become unrelated tokens. That would spread each concept across several tokens, leaving alignment no single embedding per concept.
- **Not characters:** shared letters between words could break a symmetry between interchangeable entities, and sequences would be several times longer.

Tokenising is a separate thin layer, so a character-level robustness check can be added later on the same corpora. The choice must be stated in the pre-registration.

## 3. `wordfreq` for the common-English word list

The 20,000 most common English words come from `wordfreq.top_n_list("en", 20000)`. The package stopped updating in 2024, so the list is stable. Its version is pinned in the lockfile and recorded with each vocabulary. The data is CC-BY-SA 4.0, so the README must credit it once the check is in use.

## 4. Tuning on the pilot world is allowed

The pilot comes before pre-registration, and the freezing rule applies from phase 4. The pilot world must never be reused as a main-condition world or as the calibration world.

## 5. One installable package, `grounding`

```
pyproject.toml
src/grounding/
  sim/          # world state, rules, stepping; world specs; symmetry search
  render/
    lang/       # vocabulary generator, grammar, English-distance check
    state/      # state-vector observations (pilot)
    grid/       # grid "video" observations (phase 3)
  data/         # corpus generation, independent seeding, splits, hidden labels
  models/       # language model, next-state predictor
  align/        # co-occurrence baseline, entity matching, later methods
  analysis/     # scoring, confusion matrices, objective diagnostic, statistics
  runs/         # run records, condition registry
configs/        # world and condition configs
prereg/         # the pre-registration
scripts/        # one-off tools run by hand
tests/          # mirrors src/grounding/, e.g. tests/sim/test_symmetry.py
runs/           # outputs (not committed)
```

## 6. Proposal rules enforced in code and tests

- **Independent streams:** each corpus pair has one root seed. The two streams get separate child seeds via `numpy.random.SeedSequence.spawn`, and each samples its own episode lengths. A test checks that no boundaries or lengths line up.
- **Hidden ground truth:** everything that reveals what a token or slot means is stored under each pair's `hidden/` directory. Training loaders never open it; only `analysis/labels.py` does, and a test fails if any other module reaches for it.
- **Symmetry tests:** small worlds are searched exhaustively against exact transition probabilities. Tests assert each world's expected group, for example {identity, agent swap} for the pilot world and the identity alone for the symmetry-free world.
- **Renderer checks:** for every symmetry, relabelling a trace and then rendering it must give the same statistics as rendering it and then relabelling. Tests cover the language, state vectors and grid video (for grid video: the same frames up to where in its patch each thing sits, each agent equally likely to get each channel, and no fixed screen positions).
- **Pre-registration firewall:** results of main conditions can't be loaded until `prereg/LOCK` records the commit at which the pre-registration was published. The calibration world is flagged so it can be used only to check the frozen method.
- **Unit of analysis:** outputs are stored as `runs/<condition>/<pair>/<restart>/`, and restarts are summarised within each pair before any statistics.
- **Reproducibility:** every run records its config, seeds, git commit, whether there were uncommitted changes, and package versions.

## 7. English glosses and what the edit-distance check covers

**Glosses.** Each concept, with its chosen WordNet sense and any hand-written extras (irregular forms such as "went", and words WordNet misses), is listed in `configs/concepts.yaml`. `scripts/draft_glosses.py`, run by hand, expands each sense into its single-word synonyms plus regular inflections and writes `configs/glosses.yaml`, which is committed and reviewed as a diff. Fixes go in `concepts.yaml`, never in the generated file. The vocabulary check reads only `glosses.yaml`, so tests, CI and the package never depend on WordNet.

- **Lexicon:** Princeton WordNet 3.0, via the `wn` package (`omw-en:1.4`), a development-only dependency.
- **No named individuals:** the script refuses any sense WordNet marks as a named person or place (for example, "Bush" the president), so only ordinary-word senses can be chosen.
- **Over-generation is harmless:** regular rules produce some non-words ("goed"). An extra gloss can only reject more candidates, which costs almost nothing.

**Scope.** Both stems and full inflected forms (`sorrun` and `sorrunek`) are checked:

- Words for actions, objects and places must be at least 3 edits from their glosses and at least 2 edits from each common English word.
- The proposal's rule doesn't cover grammatical suffixes like `-ek`; any two-letter string is likely within 1 edit of some English word. Agent names have no English gloss but are still checked against the common-word list.

## 8. Exact transition tables, with no built-in asymmetry

The simulator lists every possible (event, next state) outcome of a state with its exact probability, as a fraction. Random stepping only samples from that list, so the symmetry search and the simulator can't drift apart, and exact symmetries are tested by exact equality, not within a tolerance.

- **Events are part of the outcome.** The language stream describes events ("A drops the glass"), not just states, so a relabelling must map events as well as states.
- **Nothing in the mechanics may tell interchangeable entities apart.** Each step, one agent chosen uniformly at random acts; a fixed turn order would make the agents distinguishable. Any future tie-breaks must be random for the same reason.
- **Episode starts must be symmetric too.** As well as commuting with the dynamics, an automorphism must map the set of episode starts onto itself. Otherwise the data wouldn't be symmetric even though the rules are. This adds a condition to the proposal's definition rather than changing it.

## 9. Scoring near-symmetries

A near-symmetry is scored by comparing the real world's transitions with those of the relabelled world, state by state, and averaging over states (`sim/symmetry.py`, `sim/visits.py`).

- **Averaged over the states the data visits.** Each state is weighted by its expected share of all steps in the corpus, computed exactly from the episode-start and episode-length distributions. Counting reachable states equally would make the score depend on how the state space happens to be laid out, not on what the models see. Weights are always passed explicitly, so the choice can't be made by accident.
- **One main measure.** The violation rate is the weighted mean total variation distance: the expected share of steps on which the real and relabelled worlds disagree, matching the proposal's "how often relabelling and stepping disagree". Only this measure is used for the pre-registered rank-correlation test.
- **Reported as extras.** The evidence rate (weighted mean KL divergence: how much each step tells the two labellings apart, infinite when one world can do something the other can't), and the violation rate under equal weighting as a sensitivity check.
- **Same episode lengths in both streams.** Both streams draw lengths from the same distribution, sampled independently, so a symmetry has one violation rate rather than one per stream. The distribution is set in decision 12.
- **Only differences the streams can show.** Both renderers should expose every event, so that violations in the world are violations in the data. Where a renderer hides something, the violation rate is also computed on what that stream reveals, and both are reported.
- **Graded series.** As well as the proposal's rank correlation across all near-symmetries in a world, each symmetry studied is also broken in graded steps (habit weights of 1, 1.1, 1.25, 1.5, 2 and 4, for example) to give a dose-response curve. Habit weights are exact fractions for this reason. This adds to the proposal's test rather than replacing it.

## 10. Pilot grammar

The pilot language is built as the full language will be, so the morpheme tokens and the renderer checks are exercised from the start (`render/lang/`).

- **Word order** is subject-object-verb, unlike English: `A glass-obj take-now`.
- **Suffixes** mark each noun's role (`obj`, `to` a place, `at` a place) and each verb's tense (`now`, `past`). Subjects are unmarked.
- **Every change is said.** An episode opens by saying where every agent and object starts. Each step gives the event, then any side effects: something breaking, an agent becoming hungry. A test rebuilds the full state after every step from the sentences alone.
- **Tense carries meaning.** Steps are narrated in the present. After a step, with a set probability, a past-tense sentence repeats an earlier event from the same episode, so a model tracking the world must learn that past-tense sentences change nothing.
- **No accidental asymmetry.** The opening sentences are shuffled, and every random choice is drawn the same way whatever entities are involved. A test checks that relabelling an episode relabels its sentences and changes nothing else, for any relabelling.
- **Uniform word shapes.** Every stem has the shape consonant-vowel-consonant-vowel-consonant and every suffix vowel-consonant, so interchangeable entities can't differ in the length or shape of their names, even under a later character-level check.

## 11. Nothing about entity order can bias the swap rate

When two mappings fit equally well, as under an exact symmetry, alignment methods break the tie by taking the first best option, which means the lowest index. If agent A always had the lower token number or the first state-vector slot, every pair could resolve the tie the same way, and the swap rate would land near 0% or 100% even with perfect models. So:

1. **A fresh vocabulary per pair**, drawn from the pair's language-stream seed. The English check runs on every draw.
2. **Random token order per pair.** Token numbers come from a seeded shuffle, never from concept order.
3. **Random slot order per pair.** Agent, object and place slots in the state vectors are shuffled with the observation-stream seed.
4. **Random entity order in every alignment restart**, so a tie within a run doesn't fall to whichever entity comes first.
5. **Every shuffle is recorded** with its pair. Analysis maps results back through them before scoring, and every run stays reproducible from its seeds.

A test checks this works: on the tiny world, an aligner that ties perfectly between the two agents gives a swap rate near 50% across seeds, and near 0% or 100% with the shuffles turned off.

## 12. Corpus pairs

`python -m grounding.data.make configs/pilot.yaml --pairs 0-9` builds pairs 0 to 9 (root seeds 0 to 9) under `runs/pilot/pair-<k>/data/` (`data/corpus.py`).

- **Episode lengths** are uniform from 20 to 60 steps in both streams, drawn independently per stream.
- **Observation frames** are the start state, then the state after each step. Each frame also marks the agent that acted on that step, so every event, including a wait, is visible in both streams, as decision 9 asks.
- **Held-out episodes:** 10% of each stream's episodes, chosen at random, are kept back for scoring.
- **Layout:** the public files (`lang.npz`, `lang_tokens.json`, `obs.npz`) are all training code may read. Sentence labels, true states, the vocabulary and the slot shuffle are under `hidden/`. Each pair also gets a `run.json` run record.
- **Pilot size:** 50,000 episodes per stream (about 15 million tokens and 2 million frames), a starting point to be revised by the pilot's power analysis. With 5,000 episodes, the first trial pair's models memorised their training episodes (see decision 13).

## 13. Pilot models

`python -m grounding.models.train runs/pilot/pair-000 --stream lang` (or `--stream obs`) trains one model of a pair, with settings from `configs/pilot-models.yaml` (`models/`).

- **One architecture for both streams:** a causal transformer with 4 layers, width 128 and 4 heads, about 0.85M parameters, reading one whole episode at a time. The proposal's range starts at a few million parameters; this smaller size is for the pilot only, and the work plan scales up if H1 fails. Decision 15 enlarges the language model.
- **Language model:** predicts the next token.
- **Frame model:** predicts each of the next frame's values as an independent yes/no; decision 18 replaces this with whole frames. It isn't told which values form a block, so the structure of the world isn't handed to it.
- **Budget:** 20,000 steps or 10 minutes per model, whichever comes first. On the workstation GPU that is about 10 minutes for the language model and 5 for the frame model.
- **Best model kept:** 10% of the training episodes are set aside for validation, and the model kept is the one from the step with the lowest validation loss. In the first trial pair, held-out loss rose while training loss kept falling, which means memorisation. The held-out episodes are reserved for scoring: they play no part in training or in choosing the model, and their loss is reported once, at the end.
- **Seeds:** each model's training seed is drawn from its own part of its stream's seed, so every pair and stream trains independently. Runs are exactly reproducible on the CPU; on the GPU they may differ in the last digits.
- **PyTorch builds:** the CUDA 13.4 build on Windows (the workstation's RTX 3070 Ti, 8 GB) and the CPU build on Linux (CI). To revisit when training moves to a Linux GPU machine.

## 14. Pilot alignment

`python -m grounding.align.run runs/pilot/pair-000 --kind model` aligns a pair, and `python -m grounding.analysis.score runs/pilot/pair-000 --kind model` scores it, with settings from `configs/pilot-align.yaml` (`align/`, `analysis/score.py`). `--kind raw` runs the co-occurrence baseline.

- **What is aligned:** each model's picture of the world at each moment. That is the language model's hidden state at every sentence end, and the frame model's hidden state at every frame, from the last layer. Only public structure is used to choose these points. Opening sentences and recaps have no exact counterpart among the frames.
- **Method:** a candidate mapping is judged by how plausible the mapped episodes are to the target stream's trained model (its next-step loss), and the search looks for the mapping with the lowest loss. No labels and no pairs are used. Several restarts are run per pair; the one kept has the lowest judge loss, a score that needs no labels. Every restart is saved and scored. Decision 16 gives the reasons. The search method and the form of the map are being developed on a ladder of controls (frames to frames, then the cipher control, then language to observations) and are frozen before the main conditions.
- **Retired:** the first method, vec2vec-style matching of distributions (after Jha et al., 2025), failed every control. Its code stays until the new aligner replaces it.
- **Superseded for language to frames by decision 19.** A map trained against the judge alone can game it, by inventing or by freezing (decision 16). The judge's insight, that dynamics identify the mapping, carries over into decision 19.
- **Co-occurrence baseline:** the same method on raw statistics, with no neural model. For language, the token counts of the current sentence and the share of each token so far in the episode; for observations, the raw frame. So any gain over the baseline comes from the learned models, not the method. How to judge raw statistics without a trained model (for example a count-based model of the target stream) is Open.
- **Sampling:** alignment uses 5,000 training episodes per side, and scoring 1,000 held-out episodes per side. Both are drawn from the pair's alignment seed and shared by the model alignment and the baseline.
- **Scoring:** each held-out sentence end is mapped across, and the true state of its nearest held-out frame is the prediction. Reported: exact accuracy, accuracy up to symmetry, agreement with each symmetry's relabelling of the truth (which shows whether a pair swapped the agents), accuracy per part of the state, and all of these again for shuffled predictions as chance.
- **Firewall:** scoring refuses any condition not registered in `runs/conditions.py`, and any main condition until `prereg/LOCK` exists.
- **Entity order (decision 11, point 4):** each restart draws its own random starting mapping and its own random search order, so no tie can fall to whichever entity comes first.

## 15. A medium language model for the pilot

From the first pilot run (notes in `runs/pilot-notes.md`, not committed).

The 0.86M-parameter language model predicts well (96.8% of its next-word probability falls on legal actions) but holds the world state only weakly: a two-layer probe on its hidden states, pooled over the last 30 positions, reads places at 0.69 and object locations at 0.59-0.69. A 4.9M-parameter model (6 layers, width 256, 8 heads), trained for an hour with bf16 mixed precision and learning rate 1e-3, predicts no better (validation loss 0.406 against 0.407) but holds the state more explicitly: places 0.76, objects 0.76-0.84. This size is inside the proposal's range.

The language model's settings are in `configs/pilot-lang.yaml`, which training uses by default for the language stream. The frame model keeps decision 13's size: it already holds the state perfectly.

## 16. Why alignment must use the world's dynamics

From the first pilot run; decision 14 follows from it.

- **vec2vec fails even on the easiest control:** raw frames of one pair against raw frames of another, which differ only in slot order. Every restart scored at chance, with the two distributions matched but the wrong mapping found. On real hidden states it was also at chance, while a map fitted with true pairs showed the signal was there.
- **Why:** single moments don't show which places are next to which. In the static distribution, places with similar visit rates are interchangeable, a far larger group than the world's automorphisms. Gromov-Wasserstein matching of single frames shows this directly, mapping places by clean but wrong permutations (bush and cave swapped).
- **What works on the easy control:** judging a candidate mapping by how plausible the mapped episodes are to a trained model of the target stream. The true mapping and its agent-swapped twin score exactly the same (0.1156) and far better than random ones (0.68-0.80); a pairwise-swap search finds the exact mapping, up to the agent swap, in the restart with the best score.
- **The objective is right for language too.** Ideal mappings of language points, checked against the truth, score 0.105 under the judge; every single wrong swap of places or objects scores worse (0.118-0.274), and only the agent swap ties. Opening sentences and recaps don't hurt it.
- **But the judge can be gamed in two ways.** A flexible map can invent plausible trajectories that ignore its input, and static trajectories are very plausible to a next-step model. So the map must be constrained: with linear readouts, a correct map scores 0.153 and one with two objects swapped 0.220, while with small networks both score 0.153.
- **Still to solve:** finding a constrained language-to-observation map without labels. Gradient search, re-initialising parts of the map, matching slow components of the dynamics, and discrete summaries in the frame's format were all tried and stayed at chance, apart from one agent's place in some restarts.

## 17. A predictive-state head on the language model

From the second pilot session. The language model also has to predict the future from a summary: at each sentence end, a 64-number vector must predict the next 48 tokens on its own, through a small two-layer decoder, as well as the usual next token. What comes next depends on where everything is, so the summary is pushed to hold the whole state. It is still trained only on its own stream.

- **Why:** next-token training gave good predictions but a weak picture of the world (decision 15: places 0.76, objects 0.76-0.84). With the head, trained from scratch on pair 0 for an hour, two-layer probes on the summary read agent places, hunger, the stone and the apple at 0.97, and the glass at 0.77 (0.93 from the last layer's hidden state). A map fitted with the truth then gets 68% of frames exactly right, against 5% before.
- **Settings:** `future`, `summary` and `future_layers` in the model config (`configs/pilot-lang.yaml`); `future: 0` turns the head off. Summaries are taken at sentence ends, which are public structure. The loss is the sum of the next-token and future losses, and the best step is chosen by that sum.
- **Glass:** it lags in the summary, probably because a broken glass's place never affects what happens next.

## 18. The frame model predicts whole next frames

From the third pilot session. Alignment must run on two trained models, one per stream, so the
aligner takes its picture of how frames change from the trained frame model. For that it needs
the probability of a whole next frame and valid samples of one. Independent yes/no values can't
give either: they can't say "if agent A acted, then A's place changed, not B's".

- **Head:** a masked network (after MADE, Germain et al., 2015) reads the transformer's context
  and predicts the next frame's values one after another, each given the values before it. The
  product of its yes/no probabilities is the probability of the whole frame. It is still trained
  only on the frame stream, from scratch, with the same per-value loss.
- **Settings:** `joint` and `joint_hidden` in the model config, on in `configs/pilot-models.yaml`.
  `model.log_prob_next` scores a candidate next frame; `model.sample_next` draws one.
- **Still not told the structure:** the value order is the frame's own; the head isn't told
  which values form a block.

## 19. Alignment by decipherment on the two trained models

From the third pilot session (experiment log, entries 21-53). `python -m grounding.align.decipher
runs/pilot/pair-001` aligns a pair, and `python -m grounding.analysis.score runs/pilot/pair-001
--kind decipher` scores it, with settings from `configs/pilot-decipher.yaml` (`align/decipher.py`,
`align/structure.py`).

- **Idea:** the language is treated as a code for a hidden sequence of frames. The fit must explain
  every sentence, so it can't ignore its input or freeze, the two ways a map trained against a
  judge can cheat.
- **Two trained models:** the frame model proposes next frames (its joint head, decision 18), and
  the language model's 64-number summaries (decision 17) weigh them, as a Gaussian linear in the
  frame, softened by a power of 0.2. The words weigh them too, through shared role tables (see
  below). No table of the frame data's transitions is used. Without the summaries, alignment on
  pair 1 falls to chance (entries 43 and 45), so the language model carries it.
- **Each sentence states one fact** (`emission: sentence`, entry 44): a sentence picks one
  value that is on, or one change, and all its words come from that fact's table, the background,
  or the acting agent's place. Explaining each word separately, from any fact, left objects at
  chance on pair 1.
- **Summary inputs** (`summary_features`): the frame's values, or also their pairwise products.
  Chosen by the rule in entry 46. Products fitted to the filter's own early guesses confirmed
  its mistakes when the old word model was in use (entry 43).
- **Inference:** a particle filter, 32 guesses per language episode. Until a guess first moves,
  each episode keeps exact odds over every start frame. EM refits the tables, and from iteration 5
  the Gaussian, to the guesses' paths. The mixture weights are fixed after iteration 8.
- **Structure from each stream alone:** frame values are grouped into entities (agents' places,
  hunger and acted flags; objects' "at", "held", "broken" and "gone" values), and words into
  agents, objects, places and verbs, before the streams are compared (`align/structure.py`).
- **Shared role tables:** each kind of frame feature has one word table written in roles (this
  agent, another place, ...), plus a role for the acting agent's place. A *matching* turns roles
  into words, so a wrong matching can't be patched up by free tables.
- **Choosing the matching:** all matchings are ranked by how far apart the two streams' raw
  frequency profiles are. The top 6 are each fitted, and the fit that best explains 128 held-out
  selection episodes (words plus summaries, including the Gaussian's width term) is kept. Agents
  are fixed in one order, since their swap is a symmetry. **Known limitation for H3:** which
  agent word lands on which frame agent is then decided by arbitrary numbering, not by the
  evidence, so a 50% swap rate across pairs is close to guaranteed by construction. The main
  phase should search both agent orders and test that they tie.
- **The share of sentences that advance the frame** (0.23 stay probability in pair 0) comes from
  each stream's mean episode length: a population statistic, not a pairing.
- **Frozen after pair 0** (75% of frames exactly right, true matching selected). Pair 1 then
  failed on objects (entry 42), and the word model and summary inputs were changed in response
  (entries 43-46), so pair 1 is a tuning pair, not a confirmation. Pair 2 is run once with the
  method frozen again, only if it selects the true matching on pairs 0 and 1.
- **The proposal now names this method.** It first named representation-level methods
  (vec2vec-style, cycle-consistent, quadratic assignment), which failed here (entries 1-20). Its
  second version adopts decipherment, rewords the working definition to match, adds the
  counted-transitions control and requires the search to cover every agent order (proposal,
  "How this proposal came to be").
- **Controls:** `frame_model: counts` replaces the frame model with counted transitions from
  the frame stream (nearest seen frame where unseen). `configs/pilot-decipher-baseline.yaml` (counted
  transitions, no language model) is the co-occurrence control; `configs/pilot-decipher-counts.yaml`
  keeps the language model. On the three pilot pairs: method 59.6% of frames exactly right on
  average, without the frame model 52.6%, co-occurrence control 0.8% (entries 53 and 55, scored up to symmetry).
- **Restarts:** `seed` sets a fit's random draws (0 reproduces every result above). Restarts on one
  pair measure the method's own variance and are summarised, not counted as independent samples.

## 20. Grid video: patches for places, one cell per thing, random cells within a patch

The main observation condition (`render/grid/frames.py`, `observation: grid` in a corpus config). Experiment log, entries 56-57.

- **Layout:** each place is a 2-by-3 patch of cells, patches in one row with one-cell gaps; which patch shows which place is shuffled per pair. 8 yes/no channels per cell: two per agent (normal, hungry), two for the glass (intact, broken), one each for the stone and apple. Which channel draws which entity is shuffled per pair, so the agents differ only by a randomly assigned colour and the agent symmetry survives.
- **Within a patch** a thing is drawn in a random free cell, chosen on arrival and kept while it stays. A carried object is drawn in its carrier's cell; nothing else ever shares a cell. An eaten object disappears. Nothing marks who acted. An option (`grid_actor`) marks the acting agent's cell in a shared channel; it is a **diagnostic only** (agreed 25 November): it didn't help the fit learn hunger (entry 66), and grid video stays unmarked.
- **Public and hidden:** the grid's shape is public (in `obs.npz`); the drawing key is in `hidden/key.json`. A grid pair with root seed *k* has the same language stream as state-vector pair *k*, and its frames show the same episodes.
- **Frame model:** as decision 18, with a wider whole-frame head (1,024 hidden units for 240 values). Sampling computes each hidden unit once, at the step its inputs are known: exactly the same samples, at about the cost of one pass.
- **Open:** the frame model's own rollouts drift into impossible frames (a thing drawn twice): 14% of 40-step rollouts stay valid throughout (entry 62). Decipherment can exclude such candidates (`valid_only`), but a frame model that rarely makes them would be better.

**Decided (on Shane's authority).** Every registered grid pair is drawn this way. The open point above no longer bears on the method: the exact method builds its graph from the observed states and the frame model's probabilities of single changes, never from its rollouts.

## 21. Frame structure and word kinds found from each stream alone

Replaces the hand-written parts of decision 19 for grid video. Experiment log, entries 58-59 and 61-62.

- **Frames** (`align/units.py`): places are the connected patches where anything is ever drawn; things are groups of values of which at most one is on at a time and between which a thing's presence hands over; appearances are a thing's channels. Decipherment reads each frame as units: a thing at a place (with its appearance, `grid_units: joint`, or apart from it, `split`), two things in one cell, a thing gone. It assumes only that a frame is a grid of cells with channels.
- **Words** (`align/words.py`, `word_kinds: classes`): tokens are clustered by the distributions of their neighbours, cut at the largest jump in merge distance; where no reading fits, at the next-largest jump, and so on (entry 145: in the symmetry-free world the largest jump merged places with objects). Which classes name the things and places is decided by size, and every candidate reading is searched.
- **State vectors** (`find_units_vector`, `structure: statistics`; agreed 25 November): things as above; an agent is a thing whose every change coincides with one outside value (its "acted" flag); places are found by linking a value of another thing to the value the acting agent is always in when it changes; values that change only when an agent acts are that agent's flags or "held by" it. On all three pilot pairs it recovers the hand-written parser's structure (entry 67). The pilot's parser (`structure: rules`) stays for reproducing the pilot.
- **Counting changes for the shortlist:** a thing changes when its place changes or it disappears; this ranks the right reading of the word classes first on every pilot pair in both formats (entry 67).

**Decided (on Shane's authority).** The exact method reads exactly these units, in both formats (`configs/exact-method.yaml`, `configs/exact-method-state.yaml`).

## 22. The matching search covers every order, with screening

`align/decipher.py`. Experiment log, entries 59 and 64.

- **Every order:** for grid video, any thing word may name any thing, so the agents' order is never fixed. For state vectors, `agent_orders: all` searches both agent orders; `fixed` (the default) keeps the pilot's behaviour, so its results reproduce. Matchings that differ only in the agents' order have identical raw-count profiles, so they are ranked, screened and reported side by side.
- **Screening** (`screen`, `screen_episodes`, `screen_iterations`): raw counts alone can't separate some matchings (glass and apple, river and hill), so the closest `screen` matchings by counts each get a short fit, and the best `shortlist` by selection score get the full fit.

**Withdrawn:** superseded by decision 54. The exact search still covers every order (any thing word may name any thing); the screening belonged to the earlier method.

## 23. The summary model can learn facts the fit's own paths can't teach it (split moves)

`align/latent.py`; `split_at` and the other `split_` settings in `align/decipher.py`. Experiment log, entries 69-74.

- **The problem:** the summary model is fitted to the fit's own paths. A fact the words don't anchor (hunger) starts with no effect, and "no effect" is a local optimum: the noise term absorbs the fact's variation, so no small change improves the fit.
- **The way out:** fit the summary model to the summaries' own distribution, with each summary coming from one combination of units weighted by how often the frame stream shows it (no pairing), and for the facts of smallest effect, restart their effect along the main directions of the left-over noise, keeping a restart only if it improves the fit. It needs the fact to be a unit of its own (`grid_units: split`).
- **Order of the moves:** which facts get placed can depend on the order they are tried in, so the procedure runs in several orders and keeps the likeliest fit (`split_orders`). One thing's two appearances can also be restarted together (`split_together`).
- **Status:** under the true matching on grid pair 0, split moves after 12 particle iterations, then 4 more, read both agents' hunger at 94-97% and lift exact frames from 20% to 47% (oracle summary model: 64%; entry 74). In the full grid search (entries 81 and 85) the true matching's fit reads hunger at 94-96%; the selection then fails on near-symmetries, not on hunger. Stays Proposed until a search selects the truth.

**Withdrawn:** split moves belong to the earlier method. In the exact method, exact EM (decision 59) and the event-aware summary (decision 58) read hunger and the other weakly marked facts.

## 24. What the method assumes, and which pairs are spent on tuning

Nothing in the method reads `hidden/`, but it isn't assumption-free. These are design knowledge, not truth, and the write-up must state them.

- **The world:** frames show things that are at places, look one of a few ways, can be held by another thing, and can disappear (`align/units.py`). The parsers' thresholds (`min_hand`, `share`, `min_count`) were set on the pilot worlds.
- **The language:** each sentence states one fact, and words fill the roles this entity, other entity, this place, other place, or none (`SentenceFit` and its tied tables). Which word classes name things and which name places is decided by class size, allowing one unnamed thing (`align/words.py`).
- **Grid video draws hunger as a colour.** The frame stream has to show hunger for there to be anything to align; each pair's colours are random, so this can't separate the agents.
- **Tuning pairs:** several choices were made by looking at the truth: the count profile (entry 67), split units, summary power 0.5 and the split-move settings (entries 68-76). Tuning on the pilot world is allowed (decision 4), but it spends those pairs: **pilot pairs 0-2, grid pair 0 and pair 0 of each lured condition are tuning pairs** (the lured world, entry 84, was watched against the truth during its first search), and a success on them doesn't count as confirmation. Confirmation needs fresh pairs, run once with the method frozen.
- **Defaults:** `DecipherConfig` still defaults to the pilot's hand-written versions (`structure: rules`, `word_kinds: rules`, `agent_orders: fixed`), which reproduce the pilot's results. Once the general versions pass their searches, they become the defaults.

**Decided (on Shane's authority), updated:** the spent pairs also include grid-facts pairs 1 and 2 (the exact method's tuning pairs) and pair 0 of the first rehearsal world (`rehearsal-grid-facts`, used to develop the exact method at the main worlds' size; decision 61). The exact method reads its settings from its own config, not these defaults.

## 25. GPU memory: allocator setting for long runs

Experiment log, entry 78. The particle filter re-runs the frame model on a history one frame longer at every step, and PyTorch's memory cache fragments: one pass used 1.35 GB but reserved 13.5 GB, spilling into system memory and slowing searches two to three times. Long runs set `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,roundup_power2_divisions:8`, which changes where tensors are placed, not what is computed (one pass reserved 4.8 GB). Nothing else runs on the GPU beside a search. Caching the frame model's attention would remove the cause.

**Withdrawn:** the exact method has no particle filter, the cause of the fragmentation. GPU memory is still watched on long runs.

## 26. The symmetry-free world

The proposal's control "built to have no automorphisms", which sets the noise floor for H3. Measured with `sim/symmetry.py` (violation rates weighted by visits, episodes of 20-60 steps):

- Agent habits break the agent and place symmetries cleanly. With agent A three times as likely to move to the river or the cave, and agent B to the river or the hill, the group is the identity alone. No relabelling of agents or places is closer than 0.06.
- But every design tried keeps the objects' near-symmetries: stone with apple at 0.02-0.03, and glass with stone or apple at 0.04-0.05. They come from the objects' rules, because eating and breaking are rare, and no agent habit touches them. On grid video these are exactly the swaps the method confused (experiment log, entry 85).
- **Decided (Shane):** the symmetry-free world also tells the objects apart often, through the objects' rules (for example, an apple eaten much more often), so that its noise floor measures the method's own errors and isn't raised by near-symmetries. The exact rules are chosen by violation rate, so that no relabelling comes close.

## 27. The cipher control under decipherment

The proposal's upper bound: "word-for-word substitution of a second corpus in the same language over the same world". It was written for representation alignment. Decipherment instead reads a language as a code for the world model's frames, so a cipher of a language stream has no frames to be read against.

- **Decided (Shane):** keep a literal cipher. A second language stream over the same world, in the same vocabulary and from independent episodes, is ciphered token for token, and decipherment recovers the substitution in the classic form (Knight et al., 2006): expectation-maximisation on the channel P(code | plain), against an n-gram model counted from a plain stream, then made one-to-one (`grounding.align.cipher`, `configs/cipher.yaml`).
- **Amended (Shane): a trigram model counted from the plain stream, not a trained language model.** The classic method uses n-gram models, and forward-backward needs one; a transformer would need a different search, at about an hour of GPU time per pair, and couldn't do better than a bound that is already reached (every held-out sentence right up to symmetry on two lured-world pairs, experiment log, entry 120). A bigram was not enough: an object's word and its verb are two tokens apart (*apple -obj eat -now*), and on one pair a bigram model swapped the stone and the apple, which differ only in that the apple can be eaten. That confusion came from the model, not the world, and would have blurred the bound exactly where H3 looks. The trigram (interpolated with a smoothed bigram, over the pairs of tokens seen in the plain stream) removed it. Runs on the CPU in minutes.
- **Scored** on held-out ciphered episodes, at the main result's measure: a sentence counts as right if every token in it is deciphered correctly, exactly and up to the world's symmetries (a sentence is right up to symmetry if it matches any image of the true sentence). Token and token-type rates are reported beside it.
- **Why not state vectors as the bound:** state vectors are already reported as the easier observation format, so using them would merge two of the proposal's comparisons. And a cipher pairs two models of the same kind of data, which is the setting of the 2026 proof (Syrota et al.). It gives a reference point where errors are known to follow the symmetries, against which the cross-modal result can be compared.
- The decipherment for the cipher differs from the frame-based one, which must be stated as a change to the proposal's wording ("the same alignment").

## 28. Worlds derived from the pilot world

Decision 4 says the pilot world must never be reused as a main-condition world or as the calibration world. The lured world (`sim/worlds.py`, experiment log entry 84) is the pilot world with one added rule, and has been used for tuning and for the confirmations in entries 86-88.

- **Decided (Shane):** they count as the pilot world. The main conditions use new worlds, with other places, objects or rules, so nothing tuned on can leak into the main results. The lured world's results stay tuning and confirmation results for the method, not evidence for the hypotheses.

## 29. Grid video's world model and filter work on frames redrawn from their facts

Experiment log, entries 99-100. A grid frame also says which cell of its patch each thing was put in, which the renderer picks at random, so one world state has about seven drawings and the particle filter spends its guesses on drawings. Before the world model is trained, each frame is redrawn from the facts its own parser finds (`units.canonical_frames`): each thing in a fixed cell of its place, in its channel, a carried thing in its carrier's cell. The redrawn stream has the same facts, checked frame by frame (`python -m grounding.data.facts`). It uses only the frame stream. Under the true matching on grid pair 1, blank-start fits went from at best 25% exact to 44%.

**Decided (Shane):** it replaces the raw-frame grid method. Proposal edit 11 is applied: grid video's world model predicts frames redrawn from their facts, and the gap between the formats mostly measures what the parser must discover.

## 30. Exact inference for each object, given the rest of the frame

Experiment log, entry 106. The particle filter reads an episode forwards and weighs only the frames the world model samples; at a drop it often hands an object to the other agent. Given the fit's decode, each object's whole history (things two others can carry, from the parse) is re-inferred exactly by forward-backward over its states, weighing the word tables, the learned world model's probability of each change, the stay probability, the summary model and validity. Under the true matching: grid pair 1 72.6% to 78.7% exact, pair 2 30.6% to 43.9%; training on those histories lifts pair 2 further (47.7% after 3 rounds).

**Decided (Shane):** part of the method; proposal edit 12 is applied. Its world-model step uses the learned frame model, not transitions counted from the frame stream, which are the lookup-table control. It lives in `grounding.align.objects` (settings `exact_objects` and `exact_objects_from`); the diagnostic scripts that first tested it are in `scripts/diagnostics/`.

## 31. Exact-symmetry test on state vectors, with a pooled grid swap rate

The swap-rate equivalence test needs about 100 independent pairs per exact-symmetry condition (proposal edit 15). Under the method of the time, a grid-video pair cost about 13.5 GPU-hours (about 1.4 to train both models, about 12 to search); a state-vector pair about 1.6. So 100 grid pairs would take about 1,350 GPU-hours, half the budget.

**Decided (Shane):** the decisive, fully powered swap-rate test runs on state vectors, in one small world built for it (132 pairs, about 210 GPU-hours: the base world's three exact symmetries are tested as an intersection-union test, each at 0.05 without correction: 132 pairs give power 0.81 for all three to pass, 100 pairs 0.53). The cross-modal test of the same prediction is a pooled swap rate over the grid pairs of the other main conditions, in every world where the symmetry is verified to hold in both renderings, with a pre-registered check that the rate doesn't differ between worlds. If enough grid pairs result, the pooled rate gets the same equivalence test; otherwise it is reported as supporting evidence. Proposal edit 18.

## 32. A cheaper grid search before the method is re-frozen

Almost all of a grid search's time is the split step (20-27 minutes per fit), times four fit variants, times six finalists; the lookup-table control, which has the same split steps without the trained world model, took nearly as long. Two candidate speed-ups: fewer fit variants (a method change, to be checked on the tuning pairs and the calibration world), and exact speed-ups of the split step (bit-identical, measured first, per CLAUDE.md).

Findings so far (experiment log, entry 115): fewer variants would cost accuracy (each tuning pair needs a different one); stopping split trials early is unsafe; reusing the normaliser changes decisions, so it is a method change; forking variants 3 and 4 from variants 1 and 2 (`fork_variants`) is exact and 1.8 times faster.

Entry 116: exact speed-ups, on by default (bit-identical to the committed code, checked on the CPU, on the GPU and on real data): the split step's arithmetic fused into a few GPU kernels, repeated split trials reused, and the waits for the GPU removed from the split step, the particle filter and the language model's training. Together with forking, a grid search is about 3 times cheaper. Three method options, off by default, for the re-freeze: the frame model's sampler with its hidden units sorted by degree (`sampler_order: degree`, 1.65 times faster sampling), fit and selection episodes batched by length (`sort_episodes`), and the word counts added in a fixed order on the GPU (`deterministic`), without which a fit doesn't reproduce itself. The first two are under test on the tuning pairs (entry 117); Shane chose the third for the re-freeze, once two runs with it are checked to agree exactly.

Entry 124: the exact speed options (environment switches, off by default until the whole-search check) now cover the main worlds' shapes (grid frames of 270 values, state frames of 56) and the row counts a real search uses, and the split step's fused path covers the main worlds' view counts. A bug in the recorded sampler is fixed (its recording was reused for a new generator that happened to get a freed one's id), so earlier searches can't be reproduced bit for bit by any changed code; the whole-search check compares the committed path with every option on, both on the fixed code. On the main worlds the split step dominates: it grows with the number of distinct unit views (122,902 on the rehearsal grid world, 241,205 on the rehearsal state world, against 23,184 on the pilot grid), so the frozen method's split moves would cost several hours a pair. Reducing them is a method question (entry 124), not a speed option.

**Proposed:** test both before the method is frozen for the main conditions. A 2-3x cheaper search would bring the grid conditions from about 1,700 to about 800 GPU-hours.

**Withdrawn:** the earlier method's search; the exact method's speed is decisions 57 and 60.

## 33. The main worlds: one new base world with switchable symmetries

Design note: `docs/world-design.md`. The proposal requires new worlds, not pilot variants, with symmetries that can be switched one at a time and computed in advance.

**Decided (Shane):** one new base world, built from scratch: two interchangeable agents, four places on a ring with one feeding place (leaving one exact mirror), and four objects (one breakable, one edible, two with identical roles). Its automorphism group has exactly 8 elements: the agent swap, the place mirror and the object swap, in every combination; 129,024 states. Every main condition is made from it by one switch (the near-symmetry ladder, the interventions, the noise floor, the overlap sweep), and a second, separately built calibration world checks the frozen method. The pilot's kinds of event are kept. The overlap sweep mixes kinds of difference: missing objects, missing events and an extra place.

## 34. Pre-registration on OSF, with outside feedback sought separately

The proposal requires the predictions, thresholds and tests to be published before the main conditions run (phase 3 gate). A peer-reviewed route (a registered report) would add outside review but hold the main runs for weeks to months; a public registry fixes the timestamp at once.

**Decided (Shane):** the pre-registration is published on OSF as soon as it is written, timestamped and public, and mirrored on the website's pre-registration page with the code commit it names tagged in the repos. Outside feedback is sought separately from researchers in the area (for example the authors of directly related work), without holding up phase 4.

## 35. Spare words: matchings with one more or one fewer thing-word than things

The overlap sweep (H4) has streams that name different things: at level 2 the language names an object the observer never sees, so there are more thing-words than things in the frames. The search offered only exact matchings, falling back to one fewer word when none existed; with the agents and objects in separate word classes that fallback could be taken wrongly before a spare-word matching was ever tried. The method can't know which condition it is in.

**Decided (Shane):** the grid search offers all three cases together (exact, one spare word left out of the matching, one thing no word names), and its screening and selection score choose among them (`spare_words` in the decipher config, off by default so existing configs reproduce exactly). The fit needs no change: a word outside the matching is treated like any other word. On tuning pairs 1 and 2 the wider candidate list (60,480 against 17,280 matchings) leaves the true reading's rank by raw word counts unchanged (6th and 1st) and puts no new candidate in the 24 screened (`scripts/diagnostics/rank_extended_matchings.py`), so it costs no time or accuracy when nothing is missing. Its first real test is an overlap pair in the pilot-derived lured world (the observer lacks the stone; condition `pilot-grid-overlap`), never a main world. Part of the re-freeze (decision 32). The exact method keeps spare words on in its method config, for every world.

## 36. The language model trains for a fixed 50,000 steps, not a time limit

The language model's training was capped at 60 minutes and always stopped there, partway through its 150,000-step schedule: 42,594 steps on grid pair 3, 50,823 on lured pair 1. So the model depended on how fast the GPU ran: a speed-up would have given more steps and a different model, and a busier GPU fewer steps and a weaker one, and a rerun from the same config, seeds and commit needn't give the same model.

**Decided (Shane):** the frozen method trains the language model for a fixed 50,000 steps, stopping partway through the same 150,000-step learning-rate schedule, which keeps it closest to the models the method was tuned on (`configs/lang-50k-steps.yaml`; `schedule_steps` in the training config). The time limit stays only as a guard that is never reached. Training speed-ups then save time without changing the model. The grid frame model, which never reached its 25-minute limit but could on a slow or busy GPU, gets the same treatment: a fixed 20,000 steps (`configs/grid-frame-model.yaml`).

## 37. The two leading finalists are fitted again from a second seed

A single fit can lock onto a wrong reading of one fact from a bad start and never recover: on tuning pair 1 the plain variant reached 85.2% from seed 0 and 20.0% from seed 1 (entry 116). A search's four variants are only two independent fits per finalist, since forking continues variants 3 and 4 from 1 and 2. In the frozen search on fresh pair 4, the true reading would have lost to its mirror image by 0.05 had its edits path drawn a bad seed. A seed failure that hands the search a mirror reading would look like a symmetry confusion, which is what H3 counts.

**Withdrawn** with the particle-filter method: the exact method has no finalists, and its fits use expected counts rather than sampled histories, so a fit depends on its seed only through rounding; close calls are settled by full fits from scratch (decision 56). Formerly: after the finalists are fitted, the two with the highest selection scores are fitted again, every variant, from the next seed, and each keeps the fit its selection score prefers (`reseed_top: 2`; off by default). A true reading among the leaders then loses only if both its seeds fail. It costs about 1.1 hours a grid search. Confirmed with full searches on tuning pairs 1 and 2 before the method is re-frozen (decision 32).

## 38. The scrambled world: every consequence drawn at a rate shared by all entities

The proposal's scrambled-world control has "the same entities, randomised causal rules", to show alignment that comes from co-occurrence rather than causal structure (H2), and to be the baseline for the causal-consequence probes and the continuation test (H1). Two readings were considered: (a) rewire the effects, so that what an action does no longer depends on which entity is involved; (b) keep the states and how many outcomes each has, but send each to a random, fixed next state.

**Decided (Shane): (a).** A scrambled world (`make_world("scrambled", base="ring")`; `World.scramble`) has the base world's agents, objects, places and kinds of event, and the language and both observation formats describe it faithfully. But no consequence depends on which entity is involved:

- an agent can move from any place to any other; the moves' total weight equals the base map's mean number of neighbours, so agents move as often as in the base world;
- any dropped object breaks, with a chance equal to the base world's share of fragile objects;
- a hungry agent can eat at any place, weighted by the share of feeding places, and can eat any object it holds, weighted by the share of edible objects;
- preferences that single out an entity (habits, `takes`, `drops`) are removed.

The consequences are drawn afresh at every step, not from a table fixed per world: a fixed random table would be a world with its own consistent rules, which a language model could learn as well as the base world's, and then it could not serve as H1's baseline for predicting consequences. With every rate shared, every relabelling of the agents, of the objects and of the places is a symmetry (tested on the tiny world: all 24). Grid video gives every object a broken appearance, since any object can break (`World.breakable`); worlds that aren't scrambled are drawn exactly as before.

**Decided (Shane): it is scored up to its base world's symmetry group**, not its own (`symmetry_group` in `grounding.analysis.score`). Scored against its own group, every relabelling would count as correct and accuracy up to symmetry would be near 100% by construction; against the base world's, "accuracy up to symmetry" is the same measure for the control as for the condition it is compared with in H2. The pre-registration states this.

## 39. Grammar only: every word redrawn at random, keeping kinds, frequencies and frames

The proposal's grammar-only control is "invented syntax with random words and no world behind it", the baseline for H1's state probes: probes that read world state from the language model must beat it, or what they read could be grammar alone.

**Decided (Shane): word frequencies are kept.** A grammar-only stream (`grammar_only: true` in the corpus config; `grounding.render.lang.control`) is rendered from a world's episodes as usual, and then every stem is replaced, each on its own:

- an agent, object or place by one of the same kind, drawn with that kind's frequencies in the whole stream;
- a verb by one seen in the same sentence frame (the sentence with its stems blanked, its suffixes kept), drawn with its frequency there, so every sentence stays grammatical: a verb that takes a place keeps a place.

Suffixes, sentence lengths and order, and episode boundaries are unchanged, and the vocabulary is the ordinary one, so the English-distance rules hold. Nothing in a sentence then depends on the world's state or on any other sentence. The hidden labels stay those of the episodes the stream was rendered from, which is what the probes are scored against. The redrawing uses its own random part (`grammar`, appended to the language stream's parts), so ordinary corpora are bit-identical to before (checked against the previous code for state vectors, grid video and an overlap pair).

## 40. How H1's probes and continuation test are run

The pre-registration fixes H1's comparisons and thresholds (30 November): state probes against the grammar-only control, causal-consequence probes and the continuation test against the scrambled-world control, each by a one-sided permutation test across pairs with a minimum difference of 10 points. It doesn't yet fix how each is computed, and those choices must be fixed before any main-condition language model is probed, or a later choice could be tuned to the results. The code is written afterwards, on pilot-world pairs only.

**Decided (Shane), as proposed, and stated in the pre-registration:**

- **Models and points.** For each of the 10 pairs per world (base, scrambled, grammar-only), the language model trained by the registered config (now `configs/lang-v4.yaml`), read at its last layer at every sentence end (the full stop), the same points the alignment uses. Every layer is also reported, but only the last is tested, so no layer is chosen by its result. Probes are fitted on sentence ends from training episodes (up to 20,000, sampled with the pair's seed) and scored on sentence ends from held-out episodes (up to 10,000).
- **State probes.** One probe per fact of the world state after the step a sentence belongs to (the start state, for the opening sentences): each agent's place, each agent's hunger, and each object's location (at a place, carried by an agent, broken at a place, or gone); 8 facts in the base world. Each probe is linear (multinomial logistic regression with a fixed small L2 penalty, fitted to convergence), scored by held-out accuracy. For each fact, the base world's accuracy is compared with the grammar-only control's; the state-probe criterion holds if every fact passes, an intersection-union test, so each fact is tested at 0.05 without correction. Two-layer probes are reported beside them, untested: the pilot found a language model whose object locations a linear probe read at 0.43-0.63 and a two-layer probe at 0.97 (experiment log, entry 42), so the two-layer result shows whether a linear failure means absence.
- **The continuation test** (Vafa et al., 2024, adapted to random dynamics and scored as rates). Pairs of held-out prefixes, each ending at a step boundary, are drawn in two kinds: *same-state* pairs (different histories, same true state) and *different-state* pairs (states that differ in exactly one fact and whose next-event distributions differ in the base world by a total variation of at least 0.1, so a perfect model of the base world would tell them apart). For each prefix, the model's probability of every sentence that could come next (every event possible from either state, rendered as its sentence, scored by teacher forcing and renormalised over that set) gives a next-sentence distribution, and the two prefixes' distributions are compared by total variation. A pair is told apart if that distance is at least 0.1. Compression is the share of same-state pairs not told apart, distinction the share of different-state pairs told apart, and the test's rate is their mean. The pairs are chosen by the **base world's** dynamics in every condition, so the scrambled world's model is asked to tell apart the same kinds of states; in its world most of them lead to the same next events, so a high rate there would show distinction that doesn't come from causal structure. 1,000 pairs of each kind per model.
- **Causal-consequence probes: a problem, and a proposed fix.** A probe trained on true labels can learn a rule itself: at the end of "A drops the jar at the well", a linear probe for "the jar is broken" can succeed from the word "jar" alone, since in the base world only the jar breaks. The probe would then pass because the world is predictable, not because the model knows its rules. The proposed fix measures consequences by the model's own predictions, with no probe fitted: after each sentence whose step has an unsaid consequence (in the language, a drop: whether a "breaks" sentence follows), the share of cases where the model's prediction matches what followed: it predicts the break when it gives the sentence saying the object breaks a probability above one half (of the two outcomes, the more probable). Up to 2,000 held-out drops per model. Implemented in `grounding.analysis.h1`. The base world's consequences are fixed by which object was dropped, the scrambled world's by a shared chance of 1 in 4, so its model can reach at most 75% there. This departs from the proposal's wording ("causal-consequence probes"), and the pre-registration says so. The alternative, keeping a probe as worded, would partly measure the world rather than the model.
- **Intervention tests** (the proposal's methods table) are exploratory and reported, not tested: editing the hidden state along a state probe's direction (Li et al., 2023) and measuring the change in the model's next-sentence distribution.

## 41. Main conditions derive each pair's seed from the condition's name

Pair *k* of every corpus config used root seed *k*. With several main conditions, pair 0 of every ladder level, intervention and overlap level would then share its vocabulary draw, token numbering, observation key and random streams, which correlates pairs across conditions and breaks the exchangeability that the registered permutation tests across conditions assume (raised by an independent review of the pre-registration).

**Decided (Shane):** a corpus config may set `seed_namespace`; pair *k*'s root seed is then the first 32 bits of SHA-256("*namespace*:*k*") (`CorpusConfig.pair_root`). Every main condition sets it to its own name, and `grounding.data.make` refuses to build a main condition without it. Pilot and calibration configs leave it unset, so every existing pair regenerates exactly as before. Everything downstream (models, alignment) already derives its seeds from the pair's recorded root seed.

## 42. Near-symmetries of three kinds and two mechanisms, matched on symmetry cost

An independent review of the pre-registration pointed out that a graded result on the ladder alone could not say whether confusion depends on the world or on the place mirror in particular, nor whether it comes from the dynamics or from word frequencies, since the ladder's habit makes the meadow's word more frequent.

**Decided (Shane):** H3 (b) keeps its framing and is tested across three kinds of entity and two ways of breaking.

- **Flow mirror** (`ring(mirror_flow=w)`): both agents, leaving the meadow, prefer the ford, and leaving the tower, prefer the well, by weight *w*. This drifts one way round the ring. It needs habits tied to the place moved from (`Habit.origin`). How often the meadow and the tower are visited, and gone to, stays exactly equal (computed by `scripts/worlds/near_symmetry_kinds.py`), so word frequencies cannot tell them apart.
- **Object ladder** (`ring(takes=(1, 1, w, 1))`): agents take the bead more readily than the pin. Weights on how readily objects are dropped reach lower violation rates for the same weight; take weights above about 20 level off near 15%.
- **Levels matched on cost.** Each kind has a level at symmetry costs of about 0.001, 0.02 and 0.16:

  | Kind | Weights | Symmetry costs |
  |---|---|---|
  | Flow mirror | 11/10, 3/2, 3 | 0.0012, 0.0217, 0.1587 |
  | Object ladder | 5/4, 9/4, 10 | 0.0014, 0.0205, 0.1578 |
  | Ladder | 11/10, 3/2, 3, 5 | 0.0012, 0.0217, 0.161, 0.334 |
  | Interventions | 5/4, 2, 5 | 0.0024, 0.0245, 0.134 |

  At matched cost the violation rates differ, so the two scores make different predictions.
- **Pair counts.** 15 pairs per level of the ladder, the flow mirror and the object ladder; 10 per intervention level. Every symmetry not broken by design stays exact, which is checked by renderer-check tests for the flow and object worlds.
- **Tests and power.** A simulation of the pooled rank test and the one-curve test is reported in the pre-registration (Section 3.3).

## 43. A near-symmetry must have finite symmetry cost

The table of every same-kind transposition in every main world (`scripts/worlds/transpositions.py`) showed that exchanging two objects with different rules has a low violation rate: jar and bead 4.3% in the base world, pear and bead 2.4%. The same holds for the well and the ford (6.4%). The events that tell them apart (a break, eating, feeding) are rare per step. Under the registered rule, any relabelling below 10% is a predicted confusion, so H3 (d) would have excused nearly every object confusion. Each of these relabellings has infinite symmetry cost: the relabelled world gives probability 0 to an event the world produces, so one such event settles it.

**Decided (Shane):** a relabelling counts as a near-symmetry only if its symmetry cost is finite. H3 (d)'s predicted pairs are then those exchanged by an automorphism, by the relabelling a condition breaks by design, or by a finite-cost relabelling with a violation rate below 10%. This narrows what is excused, so it tightens the test. It also refines the proposal's definition ("a relabelling that almost commutes with the dynamics"), and the proposal and pre-registration state it.

## 44. A rehearsal world checks the frozen method at main size

The main worlds (129,024 reachable states) are larger than any world the method was developed on, so the frozen method's cost and reach at that size are unknown before the main conditions run.

**Decided (Shane):** a rehearsal world (`worlds.rehearsal`) is built to the main worlds' make-up (two interchangeable agents, four places, four objects with one fragile and one edible, one feeding place) but to a different shape: a diamond, with different names. It has 8 automorphisms (`tests/sim/test_rehearsal.py`). One pair in each format (`configs/rehearsal-grid.yaml`, `configs/rehearsal-state.yaml`) is run once with the frozen method, unchanged; the result is reported and is not a test. The rehearsal world is used for nothing else.

The first rehearsal grid pair (`pair-000`) was used to choose the split step's view cap (experiment log, entry 125), so it is spent. The exact method was later developed on that pair at main size, so the frozen method is checked on a new rehearsal world instead (decision 61), and this world's `pair-001` stays unused. The state rehearsal pair was used only for exactness checks and cost measurements, and stays.

The state-vector world model trains for a fixed number of steps (`configs/state-frame-model.yaml`), like the language model (decision 36), so its training does not depend on how fast the GPU runs.

## 45. Overlap pairs are scored up to both worlds' symmetries

The transposition table (decision 43) showed that two overlap worlds gain exact symmetries the base world lacks: without feeding at the well, the well and the ford are interchangeable (indeed all four places, on the ring); without breaking, the jar, bead and pin are. At overlap level 4 the language world has the first and the observation world the second, so a reading that exchanges the jar's and the bead's words is as good as the true one, by the same argument as for any exact symmetry. Scoring up to the language world's group alone would have counted that as an error.

**Decided (Shane):** a pair whose streams come from different worlds is scored up to every relabelling of the language world's entities generated by both worlds' automorphisms, entities matched by name (`two_world_group` in `grounding.analysis.score`; tested on a small level-4 pair: 32 and 24 automorphisms generate a group of 96). This applies to accuracy up to symmetry (H4) and to H3 (d)'s predicted pairs.

## 46. Models train in deterministic mode

Two trainings of the same language model, with the same seeds, code and data, ended with held-out losses of 1.180207 and 1.180211 (`scripts/diagnostics/train_exact.py`): some of the GPU's additions (an embedding's gradient, for one) finish in whatever order its threads do. The search reproduces itself (`deterministic: true` in the frozen alignment configs), but training did not, so the claim that every run reproduces exactly from its config, seeds and commit was not true of trained models.

**Decided (Shane):** the training configs set `deterministic: true` (`TrainConfig.deterministic`): PyTorch's deterministic algorithms, with cuBLAS's fixed workspace. Two trainings then agree bit for bit. It cost about 5% a step (143-150 ms against 138-140 over 300 steps, with evaluation), which finding the summary's sentence ends without waiting for the GPU (exact under this mode: every weight equal) more than recovers (137 ms). The world models are checked the same way (`scripts/diagnostics/train_obs_det.py`).

The calibration pairs' models were trained before this, without it. A model trained in deterministic mode is a draw from the same procedure, which differed between runs only in the last bits, so that earlier version's calibration check stood. (The current method is checked on a new calibration world, decision 61.)

Deterministic mode also fills every new tensor's memory with NaN before use, a guard against reading memory never written. Training reads no such memory, so it is switched off (`torch.utils.deterministic.fill_uninitialized_memory`; `GROUNDING_TRAIN_FILL=1` restores it): every weight is the same bit for bit after 300 steps (`scripts/diagnostics/train_variants_check.py`), and a step is about a sixth faster.

## 47. The language model's training step is graphed

A language model's training step took about 93 ms for a 6.5-million-parameter model whose arithmetic needs well under 20 ms: a profile showed about 1,130 kernel launches a step, and 32 calls to `randperm` a step (choosing each episode's sentence ends for the summary), each run through the computer's side and so a wait for the GPU. Training is about a sixth of the compute budget.

**Proposed** (Shane accepted the change in random draws, 2 December), behind `TrainConfig.graphed`, until its check (`scripts/diagnostics/train_graphed_check.py`) and a full-length comparison pass: each training step is recorded once per padded batch length as a CUDA graph and replayed.

- Batches are padded to a multiple of 64 tokens (capped at the model's context), so a few graphs cover every step. Padding comes after every real token, so causal attention and the loss, which ignores padding, are the same mathematics; only the rounding of the larger shapes differs.
- The summary's sentence ends (16 an episode, chosen uniformly at random without replacement) are drawn on the computer's side by their own seeded generator and padded to a fixed count with an anchor whose next tokens are all padding, which adds nothing to the loss. This draws different random sentence ends from the plain step's `randperm`: equivalent to another seed, not another method.
- The optimiser is AdamW in its capturable form, with the learning rate held on the GPU and set each step.
- The first 3 steps run eagerly, then each length's step is recorded and replayed; every step runs once. Training stays deterministic, and a graphed run reproduces itself bit for bit.

It is accepted if graphed training reproduces itself and its losses are within the spread between training seeds, and adopted only for models trained after that; the calibration pairs' models stand as trained.

**Decided (on Shane's authority).** Its acceptance check passed (a graphed run reproduces itself bit for bit; losses within the spread between training seeds), and it is part of `configs/lang-v4.yaml` and `configs/lang-v5.yaml` (decision 60).

## 48. Training batches are packed, not padded

A training batch's episodes are padded to the longest of them, and episodes average about two thirds of a batch's longest, so about a third of every step's work is on padding, which the loss then ignores.

**Proposed**, behind `TrainConfig.packed`, until its check (`scripts/diagnostics/train_variants_check.py`, against the spread between training seeds) and a full-length comparison pass:

- The language model's backbone runs on the batch's episodes packed end to end, with attention kept within each episode (`LanguageModel.loss_packed`, PyTorch's variable-length attention). Causal attention never let a real token see padding, so this is the same mathematics; the same tokens, targets, sentence ends and random draws are used. On a real batch the packed and padded losses agreed to every printed digit; only the rounding of the different shapes differs.
- The frame model's head (most of its step) runs on real frames only (`FrameModel.loss(packed=True)`); the same values are averaged in the same order.
- Over 3,000 steps of grid pair 1, alone on the GPU: a language-model step 51.2 ms packed against 59.3 ms; held-out losses 0.8285 and 0.8272 packed (two seeds) against 0.8244-0.8353 for three seeds of the plain step. Two packed runs agree bit for bit. The frame model is no faster packed (15.4 ms against 15.1), so only the language model would use it.

It is accepted if packed training reproduces itself and its losses are within the spread between training seeds, and adopted only for models trained after that.

**Decided (Shane):** packed batches for the language model in v3 (`configs/lang-v3.yaml`); the frame model stays unpacked. A full-length run (50,000 steps, the first rehearsal grid pair, against its plain model) is reported in the experiment log.

## 49. The split step's cost on the main worlds

The split step fits the summary model's mixture over every distinct unit view the frame stream shows (pruned to 0.999 of the frames), and its cost grows with their number. The rehearsal worlds (decision 44) have about five times as many as the pilot: 122,902 on the grid world and 241,205 on the state world, against 23,184 on the pilot grid, and the views are spread so evenly that pruning harder barely helps (0.9 of the frames still keeps 83,099 and 163,530). The frozen method's split moves would then take about 13 minutes a step on the main grid world, and a grid search and its lookup-table control have 16 steps each: about 7 hours a pair from split moves alone (experiment log, entry 124). The exact speed-ups don't close that gap.

**Direction chosen (Shane), to be validated:** cap the split step's views (`split_views`, taking the commonest; drawing them by prior, `split_views_sample`, if the cap loses facts). Two orders instead of three (`split_orders: 2`) was dropped: over 274 past split steps the third order beat the first two by more than 0.01 in only 3% (`split_orders_stats.py`), but traced on three saved states it ran no extra trials and cost nothing, its trials all repeating cached ones (`split_trace.py`, entry 125). Every second summary (`split_summary_step: 2`) was dropped: replayed from three saved split states with the view cap, it lost 2.9 in likelihood on one (entry 124). Each change is checked on the tuning pairs, then the calibration world, before it enters a frozen config.

**Open (for Shane), the background:** a method change for the main conditions, checked on the tuning pairs and the calibration world before the main conditions: for example a fixed number of the commonest views in the split step (`split_views`), every second summary (`split_summary_step`), or fewer orders of the weak facts. Both options exist, off by default and in no frozen config. First evidence, one saved state of grid pair 1: the commonest half of the views reached a higher score on all of them, in half the time (entry 124).

**Withdrawn:** the split step belongs to the earlier method.

## 50. A cold fit learns each position's background/fact mixture

Each word position mixes a background (word frequencies with no world behind them) and the facts' word tables. A fit started from scratch must learn that mixture from its first round (`tables_mix=1`), not keep the starting 50/50. With the mixture fixed, half of every word is explained by a background that already knows every word, so the fact tables never commit, and every cold start stalled at 7-15% (pair 1). With it learned, the cold start reaches the joint stage at 49.7% (pair 1) instead of ~36% at best. It also helps a fit started from a search finalist: the main pair rose from 82.5% to 85.6%.

**Decided (on Shane's authority)**, as part of the exact method.

## 51. Kind tying is decided on informed tables, from the matching's own ties

Kind tying shares word tables between things of the same structural kind, pairing their appearance channels by the language's own words-only likelihood. Three rules:

- Each decision starts from the matching's own ties, not the fit's current ones. Before, a later decision tied on top of an earlier one, and two different choices merged both agents' appearance units into one table (pair 1: hunger lost its direction).
- A pairing the language can't distinguish (likelihood gap below 1e-4 nats per sentence) is left untied. Before, the first pairing won the tie, which is the renderer's arbitrary channel order (pair 2: one agent's hunger was read backwards). That is a renderer breaking a symmetry, which the proposal's renderer checks exist to catch.
- A cold fit's words-only rounds run untied; tying is decided at the start of the joint stage, when the tables can tell the pairings apart (gaps of 0.024 and 0.087 nats per sentence on pairs 2 and 1, both choosing the correct pairing).

Result from cold: pair 1 75.0% (warm pipeline 74.4%), pair 2 87.2% (warm 80.7%), both agents' hunger at 0.97.

The choice uses only the language; the world's dynamics are never consulted, so a symmetry broken through the dynamics leaves the method unchanged (as with kind tying before).

**Decided (on Shane's authority)**, as part of the exact method.

## 52. A fit runs as one process through its stages

A fit's stages (words-only rounds, then the summary from the words and joint rounds; and refits) run in one process (`sN.key=value` options per stage), keeping the batches, graph and caches in memory. At each stage boundary the process repeats exactly what a fresh process does after loading the saved state. Checked against chained processes: word tables bit-identical, the summary model within 3.5e-6, the same as two chained runs differ from each other (GPU summation order). 11% faster on a two-stage fit; it also makes multi-stage tests cheaper to write and run.

**Decided (on Shane's authority).**

## 53. The exact engine lives in the package, proven identical to its prototype

`grounding.align.exact` holds only the method's path (graph, decoder, kind tying, inverse prior, summary model, EM round, schedule, relabelling, cancellation matrix, search, runner); the prototype script stays as the diagnostic bench with its experimental options. Every module is tested against the prototype on a tiny pair that builds and trains in seconds on the CPU, and agrees to the bit (13 tests). The runner writes the decipher scorer's format with the run record, so results are scored behind the pre-registration firewall like every other method's.

**Decided (on Shane's authority).** The guarantee is the plain path's; the fused GPU path is tested against it to rounding (decision 57).

## 54. The matching search resolves count mismatch's near-ties as swaps, on equal footing

Every matching the word classes allow is ranked by count mismatch (unchanged). The near-tied top candidates differ from the best by a few independent two-way swaps (pair 1: five). After a full cold fit of the best, each swap is compared with the best on equal footing (both refitted from that fit with exactly the swap's slots reset), scored by the engine's held-out likelihood; winning swaps are kept and the search repeats once. Rejected: a matching that emerges with no search (it never leaves the symmetric start); comparing a candidate with the source matching refitted (it compared two wrong matchings whenever the source was wrong); scoring before any joint round (6 of 8 correct). On equal footing the full refit ranked the truth first in 8 of 8 comparisons on the tuning pairs.

**Decided (on Shane's authority)**, as amended by decision 56 (margins of three standard errors; near-ties settled by equal-footing cold fits).

## 55. Every word position is read

Sentences are read to their full length (the longest sentence in the language stream; 7 on the grid worlds), so the drop sentence keeps its tense. On pair 1 the words-only stage rose from 33% to 41%; the final accuracy was unchanged (75.0%).

**Decided (on Shane's authority).** `configs/exact-method.yaml` reads every position on every world.

## 56. The held-out score chooses between matchings only, by a margin; the schedule is fixed

The engine's held-out score (the joint log-likelihood per sentence on the selection episodes) is
used only to compare matchings fitted on the same schedule. It is not used to choose a schedule or
to stop rounds: on tuning pair 1 it separated a 54% fit from a 75% fit by 0.41 (19 standard
errors) but preferred a 67% fit to the 75% one by 0.045 (2 standard errors), because the remaining
errors are facts no later sentence mentions, which cost accuracy at every sentence but almost no
likelihood. Its noise on 128 held-out episodes is about 0.02 for a difference between two fits.

- A comparison is decided only when the difference exceeds 3 standard errors of that comparison's
  own paired difference (bootstrap over held-out episodes), so the margin keeps its meaning on worlds
  with different noise. A closer call is logged as undecided (such
  calls fall where the world's structure is ambiguous, and are reported with the confusion matrices
  for H3) and settled by evidence, as the proposal's §4.3 requires (Shane; proposal
  edit 20): both namings are fitted from cold on equal footing and the one with the higher held-out
  score is kept. The score difference is recorded (`cold_tie`): for an exact symmetry it is the
  score tie that H3 tests. For an exact symmetry the swap rate stays at one half by design whatever
  the method does (the streams share no episodes, and names and appearances are drawn at random per
  pair). Each cold fit's score is kept, so a later pass asking the same question gets the same
  answer, and a winner's cold fit starts the next pass. An undecided swap costs one cold fit (about
  7 minutes on a main world). This replaced a seeded coin, which kept the rate at one half but chose
  the worse-fitting naming as often as the better (tuning pair 1: 79.2% under one naming of its
  agents, 86.6% under the other).
- The schedule (8 untied words-only rounds, then 3 joint rounds; refits 1 and 1) is fixed by accuracy
  on the tuning pairs (decision 24) and frozen; there is no likelihood-based stopping rule. A swap's refits are 1 words-only round and 1 joint round: in a contest on both tuning pairs (the true matching as base, every swap the search would test), they rejected every clearly wrong swap (8 of 8; 2 and 2 rounds missed one, leaving it undecided and leaning wrong) in about 45% less time. Both schedules sometimes called the agents' exact symmetry with confidence, either way: the margin's standard error covers only the sampling of the held-out episodes, not how fits vary, so a swap is counted from the reading a pair ends with, and close calls are settled by full fits from scratch.
- **Settled swaps (`--settled 10`, part of the frozen method).** A later pass doesn't test again a swap an earlier pass rejected by more than 10 standard errors while both its slots still hold the same names: the same candidate, only other slots changed. Swaps touching a changed slot, and every undecided or kept swap, are tested again. On tuning pair 2 the second pass then tested one swap instead of five (the four skipped had been rejected at 19-34 standard errors), with the same result.

## 57. The exact engine's speed-ups: exact ones by default, the sampler and fused kernels tested like method changes

Measured on a main-sized batch, where the time goes decides what changes. Two kinds of change:

- **Exact (the same numbers, checked to the bit against the committed code):** a pass that only draws sampled histories skips the backward pass, whose results it never used; a words-only pass adds no zero summary term; the summary update reuses its regression sums; log-likelihoods are read off the GPU once per batch of episodes, not once per sentence; word vectors are made for a batch's sentences at once.
- **Method changes by rounding or random numbers (Shane approved such changes for speed, 5 December 2026; each must match accuracy on both tuning pairs before it is frozen):**
  - *Sampler v2.* A moved history's previous state is drawn among the few dozen changes into its source state (a table of incoming changes, at most 32 on the main worlds), not across all 1.5 million changes. The same distribution, other random numbers; checked against the exact posterior (the sampled occupancy converges to it as 1/sqrt(samples), as the old sampler's does).
  - *Fused forward pass (Triton).* One sentence's forward step in three GPU kernels instead of about 25 passes over the changes; each change's evidence read from its list of flipped facts (at most 7) instead of a dense 79-column matrix; messages carried unnormalised, each column's scale divided out by the next step. Log-likelihoods agree to about 1e-8 relative.
- **Training (language model; off by default until tested downstream):** fused AdamW, one GPU kernel for the update (a quarter less time a step on the main worlds, which are launch-bound); and the packed step recorded as a CUDA graph per bucket of 256 tokens (a padding episode fills the bucket; its targets are ignored), its sentence ends drawn on the computer's side as decision 47's graphed step does.
- **Found on the way (not yet adopted):** the package's emission cache held about 4 GB per batch of episodes on the main worlds and pushed the GPU into shared memory (one batch's sampling pass 420 s; without the cache, exact, 19 s); and storing the forward messages in 16 bits loses the many tiny probabilities of the main worlds' graph (posterior sums 15% off a 32-bit reference; bfloat16 storage, the same size, 0.02%).
- **Exact EM's sums, fused (rounding).** The word tables' expected sums and the event effects' sums (decision 59) were dozens of small operations over every change at every sentence; each is now four Triton kernels, every sum read from a fixed list (incoming changes, outgoing changes, each fact column's changes) rather than added atomically. They match the plain path to about 1e-5 (tiny pair). With them, tuning-pair searches took 26-40% less time with the same decisions and accuracy (pair 1 79.2%, pair 2 86.25%).
- **A defect they exposed.** The fused path's PyTorch fallback read a sentence staying after a change with the change's event factor, which only an arrival carries (the kernels and the plain path read it without). It reached the exact event sums of every fused run with exact EM: 4-9% off on the tiny pair; on the tuning pairs, fixing it moved accuracy by 0.15-0.3 points with the same decisions. Fixed, with a regression test.
- **Waits removed (exact).** The exact counts picked each sentence's real rows with a boolean mask, which makes the CPU wait for the GPU, at every sentence; they are now picked once per batch of episodes, and the posterior kernel is skipped when nothing reads it. Bit-identical. A swap test on pair 2: about 130 s to about 102 s.
- **Every episode column at once (main worlds).** Profiled at the main worlds' size the passes are limited by the GPU's own work, not by launches. The kernels now handle a state's or a change's columns together, reading each incoming or outgoing change's index, and each change's flipped facts, once rather than once per column; a fact column's list is summed in spans in parallel; a sentence's node-sized evidence is made once per batch rather than three times; the event effects' per-change sums are read from each fact's fixed list of changes (sorted index additions had taken 5.7 of 13 GPU seconds per two batches); the posterior sums are one product per batch; and the staying weight reads each state's one staying change instead of all its outgoing ones. Per sentence step on the main world: exact counts 14.6 to 4.5 ms, joint posterior sums 10.1 to 2.9 ms, forward 4.2 to 1.4 ms. All within 2e-7 relative of the earlier code (most outputs identical to the bit; the log-likelihoods identical); the plain path keeps the prototype's order of additions (decision 53).
- **Considered and dropped:** both cavity re-estimates in one decode (double the columns): a decode with 8 columns is slower on the main worlds than two with 4 (memory-bound), so it would cost time.
- **Reproducible on the GPU with `deterministic: true`.** The tables' update adds in a fixed order only with the config's `deterministic` option (on in the main configs; tuning pair 2's config lacked it, so its reruns differed in the last digits, margins by a few per cent of their size, decisions unchanged), and the event effects' per-change sums now go through the same fixed-order addition.
- **Dependency.** Triton on Windows is the `triton-windows` package. With Python 3.15 it needs MSVC as its C compiler (the bundled one can't read 3.15's headers); `kernels.py` finds it. Fused multiply-adds are switched off (`TRITON_DEFAULT_FP_FUSION=0`) so that rounding stays plain.

## 58. A sentence arriving by a change reads that change's own effect on the summary

The summary model reads the language model's summary at each sentence as a function of the world's state. A sentence that reports a change (an agent drops the glass) also carries what was just said, which the state alone can't express: pair 1's glass, dropped where its agent stood and never named again, was read a place off. In the event-aware summary, a sentence arriving by a change reads the state's summary plus the change's own effect, the sum of an effect for each fact it switches on or off; a sentence staying after a change reads the state's alone. The effects are learned each joint round from the sentences sampled as arriving by changes (their residuals from the state's summary), with the same small ridge as the summary model. No truth and no symmetry are used; every change and every fact is treated alike.

Each test's rule was set before its run (at least the baseline, no fact more than 0.02 below), and it passed on all three worlds: pair 1 79.2% against 75.0%, pair 2 92.2% against 90.4% (all seven word positions), main 83.4% against 79.0%. It is on in the method's joint stage and in the search's refits (`Stage(event=True)`). Each change's switching facts are kept as a short list (at most six), not a dense change-by-fact matrix, which had pushed the main worlds' GPU into shared memory; the fused kernels carry it.

Considered and not adopted: the cavity step for every thing's facts (pair 1 +10.5 points with the event summary, but pair 2 -2.5): variants under test. An interventional summary model (each matched word swapped with the others of its kind, the language model's response measured): no effect at one observation per intervention.


## 59. Exact EM: the word tables and event effects from expected sums, not sampled histories

Each round refits the word tables from which fact each sentence's words describe, and the event effects (decision 58) from which change each sentence arrived by. Both were computed from sampled histories (8 per episode), so a fit's end point depended on its random draws: over three seeds on tuning pair 1 the held-out score spread by 0.17. Exact EM computes the same sums as expectations under the posterior (Baum-Welch), inside the decoder's own pass: no samples, no seed. Two fits from different seeds then agree to 0.002 (the GPU's atomic additions, decision 57), and the search's wrong swaps are rejected by margins two to three times wider (pair 1's stone and apple: a near-tie sampled, -0.75 exact).

End to end on the tuning pairs (search included, no truth in the method), with decisions 57's kernels and 56's settled swaps: pair 1 finds the true matching (79.2%), pair 2 the true matching up to its agents' exact symmetry (86.4%), in 25 and 17 minutes (49 and 43 the night before, without the fused sums and settled swaps). The method's default (`--estep exact`), confirmed at the main worlds' size on the spent rehearsal pair (experiment log, entry 134).

## 60. Training speed-ups: compiled, graphed, packed summary decoder; the frame model alongside

The same models, schedules and settings (50,000 steps, batches of 32, 16 sentence ends per episode for the summary), trained faster. Fewer steps, larger batches and fewer sentence ends were considered and not adopted: each would change what the summary learns (two 24,000-step models lost hunger downstream).

- **Language model** (`configs/lang-v4.yaml`): the packed step recorded as a CUDA graph (decision 47) with fused AdamW, and the transformers compiled (`torch.compile`): 60.8 to 52.6 ms a step in a short benchmark, 44 ms over a full run; 50,000 steps in 35.9 minutes (about 51 before), validation loss 0.8970 against 0.8971.
- **Frame model** (`configs/grid-frame-model-v2.yaml`): bfloat16, the joint head on real frames only, fused AdamW, compiled: 20,000 steps in 5.5 minutes (9.7 before), validation loss 0.00895 against 0.00896.
- **Validation in training's precision and packing** (`fast_eval`), read off the GPU once per evaluation.
- **Language model, further** (`configs/lang-v5.yaml`): the summary's decoder run only on each sentence end's real next tokens, packed, not on padding past the episode's end (about a tenth of its work; the same loss in float64, gradients to 5e-16, and identical on the GPU in bfloat16), and the whole planned loss compiled: 52.6 to 45.6 ms a step in the short benchmark. **Withdrawn as the registered recipe (log entry 141):** on the main-size rehearsal pair, fitted under the true reading, two v5 models read 72.8% and 74.2% and two v4 models 82.5% and 82.7%, with equal losses (next-token 0.4413-0.4419, the summary's prediction 0.4569-0.4585). No defect was found in the packing. A third v4 model then read 70.5% under the true reading (log entries 144-145), so the gap was most likely chance: models of either recipe read about 70-83%. The registered recipe stays `configs/lang-v4.yaml` (the whole planned loss is still compiled, which v4's later models also used); it costs no measurable training time (37.8 against 37.7 minutes).
- **Considered and dropped:** the frame model trained alongside the language model rather than after it (the language model keeps the GPU busy: about a minute saved a pair).
- PyTorch's deterministic mode (decision 46) costs nothing measurable here, so it stays.

## 61. A new calibration world and a new rehearsal world; the exact method's controls and state vectors

The exact method replaced the earlier one after the first calibration world had been used to check it,
and the rules (proposal §5.6; pre-registration §6.4) call for a newly built calibration world after a
change of method. The exact method was developed at the main worlds' size on the first rehearsal
world's pair 0, declared spent when first used (decision 44); its reserved pair 1 has not been aligned.
A fresh pair of a world the method was shaped on is a weaker check than a new world, so a new rehearsal
world is built as well. Both are built to shapes no other world has, and used only after the method is
frozen; the first rehearsal world's pair 1 stays unused.

- **`calibration-b`** (`configs/calibration-b-grid.yaml`, pairs 0-2): five places, a path with a branch
  (the forest and the lake both joined to the camp, then the field and the farm); feeding at the farm;
  a bottle that breaks, an egg that can be eaten, a ball; two agents. Four automorphisms (the agent
  swap and the forest-lake mirror), computed by `grounding.sim.symmetry`.
- **`rehearsal-b`** (`configs/rehearsal-b-grid.yaml`, `configs/rehearsal-b-state.yaml`): the main
  worlds' size and make-up, as a triangle with a tail (the dairy joined to the market; the market, the
  chapel and the tavern joined to each other); feeding at the dairy; a cup that breaks, a cake that can
  be eaten, a button and a medal with identical roles; two agents. Eight automorphisms (the agent
  swap, the chapel-tavern mirror, the button-medal swap).
- Their names are in `configs/concepts.yaml` with WordNet senses, so the vocabulary check covers them;
  every symmetry of both worlds survives both renderers (`tests/render/test_ring_renderer_checks.py`).
- **Controls:** the exact method's own config with only the models changed, through the runner's
  flags: the lookup-table control with `--frame-model counts` (the changes seen between consecutive
  frames, with their counted frequencies, in place of the frame model's), and the co-occurrence
  control with `--lang-model none` as well (no language model: no summaries and no prior, so every
  stage reads the words alone). Both run end to end (`tests/align/test_exact_controls.py`).
- **State vectors:** `configs/exact-method-state.yaml`, the method's config with the stream's
  structure found by its statistics (`structure: statistics`), as state vectors require.

## 62. The registered analyses as code, before any main condition runs; the conditions' configs

The pre-registration's tests of H2, H3 and H4 (Sections 5.2-5.4, 5.6) are written as code in
`grounding.analysis.registered` before any main condition has run, and checked on simulated data with
known answers (`tests/analysis/test_registered.py`): the paired and two-sample permutation tests with
their margins, Holm across H2's 15 conditions, the exact binomial equivalence test of each swap rate
(and the within-pair rule), the score tie (a″), the graded and one-curve tests of (b) (Firth's
penalised likelihood when a fit separates), (c), the noise floor and (d), and H4's degradation and
richness tests. They use scipy and statsmodels, in the `analysis` dependency group (`uv run --group
analysis`), so the method's own environment is unchanged.

The main conditions' corpus configs are in `configs/conditions/`, one per condition of the
pre-registration's Section 2.4, each world built by the base world's switches with the settings of
Section 2.3 and seeded from its own name; each is registered (main, locked against analysis until
registration) in `grounding.runs.conditions`, with its "-drawn" corpus for grid video. Every one runs
through the method's whole pipeline (`grounding.runs.pair`) on a tiny corpus
(`tests/runs/test_condition_smoke.py`, `GROUNDING_SMOKE=1`).

## 63. The rules left open in the pre-registration: the H2 margin, the checks' pass rules, how swaps are counted, the noise floor, overlap level 3, H1's consequence gain

Two outside reviews of the pre-registration (6 December) found rules it used but had not fixed, and numbers carried over from the earlier method. Decided by me on Shane's authority, then accepted by Shane (drafts in `docs/drafts/`):

- **No tie bound; (a2) is a measurement.** An exact symmetry's score difference, like its swap rate, is centred on zero by design (independent streams, names drawn at random per pair), so it can't be the informative test of H3; and the score test as first drafted was biased, measured only where the search had kept the higher of the two. Fits from scratch of the two namings differ by 0.0016 (tuning pair 1) to 0.060-0.081 (the spent rehearsal pair's agents) nats per sentence, close to the ideal evidence at the strongest near-symmetry levels (0.10-0.25). (a2) is now the method's resolution: the agent-swapped image fitted from scratch on 30 grid pairs and 10 state-vector pairs (see below), beside the relabelled image on the 55 strongest-level pairs, reported with (b). H3's verdict rests on (a1), the within-pair rule, (b), (c) and (d). A search failure in (d) is a reading scoring below the truth's by more than 3 standard errors of the paired difference.
- **The H2 margin:** 20 points, unless the exact method's lead over its co-occurrence control on a development pair is under 40 points; then half the smallest lead, rounded down, at least 5. The 43-80-point leads that justified 20 came from the earlier method.
- **Counting:** every symmetry and near-symmetry here exchanges two entities, so a pair is swapped, unswapped or not counted for that exchange from its two words alone; other errors in the reading go to (d). (d) is Holm-corrected across all its conditions together (`h3d_all`); (b) is contradicted by its test in the opposite direction (`h3b_opposite`); H4's identical-world baseline is rescored on each level's shared facts.
- **Pass rules before registration:** fresh pilot-derived grid pairs 5 and 6 must both select the true reading up to symmetry with at least 50% accuracy; calibration-b at least 2 of 3; rehearsal-b is not a test.
- **The noise floor** pools only exchanges of infinite symmetry cost, the class (d) tests: the noise-floor world's agent swap, place mirror and bead-pin swap have finite cost (violation rates 10.6-15.6%), so they are reported beside (b), not pooled. Exchanges of finite cost at 10% or more are neither predicted nor tested anywhere.
- **Overlap level 3** is the base world without the pear (language) against the base world without the pin (observation). The bead and the pin have identical roles, so the earlier pair (without the bead, without the pin) had the same dynamics on both sides with one object renamed.
- **H1's consequences** are scored as a gain over always predicting the more common outcome on the same drops: in the base world that baseline is about 82% (a broken jar can't be taken again), not 75%.
- **H2 gates every part of H3,** not only (d): each part is tested only on conditions where H2 holds, and (d) is not tested if H2 fails in the noise-floor world.
- **(a2)'s resolution is measured on grid video,** where the near-symmetries it is compared with live: the agent swap on the first 2 pairs of each ladder, flow and object level and the first 10 of overlap level 1 (30), with the first 10 state-vector pairs beside them. Every fit from scratch goes through the search's own fitting code with the frozen config (two diagnostic scripts had disagreed on one swapped fit, 0.060 against 0.081: see the deterministic-algorithms item below).
- **The scoring stage** (after the reading is fixed, with the truth): `grounding.analysis.measures`, run by `grounding.runs.pair` after scoring, writing `analysis/measures-<name>.json` (fingerprinted). It holds the true reading in the method's terms, each reading's swap classification (an exchange in which the language lacks one entity's word is not counted), within-pair naming, the screening record (the search's passes replayed from its decisions), graph coverage, and for the method's own run the objective diagnostic and the resolution fits. The search now saves its graph's changes, its cancellation matrix and each held-aside episode's score (`support.pt`, `cancel.pt`, `select.npz`), so the stage's fits reproduce its own exactly.
- **One file holds the method.** `configs/exact-method.yaml` (and `-state`) now hold every setting the method reads and nothing else: the 34 decipher settings found to be read (by recording every config field read while the grid pipeline and both controls ran, and by reading the code of the paths they don't reach), with the 11 that had been left to code defaults written out, and the earlier method's 20 unread keys removed; and the search's settings in an `exact:` section (`ExactSettings.from_yaml`). `grounding.runs.pair` reads both from the file; `grounding.align.exact.run`'s flags only override it, for diagnosis. `update_wait_moves: true` is written out: the fit had switched it on itself at its start, which is no longer needed.
- **The screening record's reach** counts a reading as within the search's reach only if the search fitted it, or it is one swap from a fitted reading and among the 32 best-ranked (the search tries only swaps into those); counting every one-swap reading would have hidden the screen's effect.
- **The cipher's config holds every setting it reads** (`order: 3`, `mix: 0.9` written out; values unchanged); each stream has 300 episodes, 30 ciphered ones held out.
- **The cipher is a registered condition** (`configs/conditions/cipher.yaml`, seed namespace "cipher", locked like the others); its runner derives each pair's seed from the condition's namespace (it had used the pair number itself) and names the condition from it.
- **The smoke test** takes its seeds from a namespace of its own ("smoke:<condition>"), so no smoke run shares a seed with a registered pair.
- **H1's registered tests** are code (`registered.h1_probes`, `h1_scrambled`, `h1`), with the consequence gain computed by `grounding.analysis.h1`.
- **PyTorch's deterministic algorithms** (`torch_deterministic: true` in the method config's `exact:` section), without their NaN fill of new memory: without them a fit at the main worlds' size ended about 0.01 nats per sentence apart depending on what had run before it in the process (two diagnostic scripts disagreed, entries 135-136); with them every fit reproduces bit for bit in every case tested, and is no slower (log entry 138; Shane's rule: adopt only if it costs little speed). This settles the discrepancy named under (a2) above.
- **The prior counts only endings the corpus shows after their onsets** (`inverse_support: true` in the method configs; `grounding.align.exact.cancel.follows`): the language model's prior measures which sentences undo another by inserting both into random real contexts, so it also measured responses to sequences the data never contain, and there two language models of one recipe disagreed (log entry 137). A candidate now counts as an ending only if the pair's own corpus shows it directly after the onset at least once; no labels, no model, 27 s of CPU per pair. Under the true reading it gains on every development fit (rehearsal pair 69.4% to 74.2% and 80.3% to 82.5% with two language models; tuning pairs 79.2% to 82.3% and 88.9% to 92.8%), against a rule fixed before the runs; a softer softmax, skipping facts the graph never ends, and a graph-compatibility filter were tested and rejected (log entry 139; Shane's authorisation to settle the prior before the freeze).
- **Verified passes** (`verify: true`, `passes: 4` in the method configs' `exact:` section): a pass's swaps, each tested alone from the same reading, are applied together only if the combined reading's fit from scratch scores higher on the selection episodes than the pass's starting reading (decision 56's rule for near-ties); otherwise they are tried one at a time, strongest first; the search stops when a pass changes nothing. The frozen pipeline on tuning pair 1 had ended on a wrong reading (6.0%) whose true reading scored 1.4 per sentence higher, because swaps applied together undid one another and the last pass's move was never checked. Verified, both tuning pairs select the true reading (87.3%, 92.3%), each search faster (29 against 54 minutes, 13 against 18); with the option off the code is bit-identical (log entry 140).
- **Two tests per near-tie** (`tie_tests: 2` in the method configs): a near-tie between the same two names is settled by fits from scratch at most twice; later passes leave it settled. Each later pass had refitted every near-tie, most of a main-size search's time. Settled after one test, a tie could not be revisited once the reading around it changed (the rehearsal pair's coin and bell named the worse way, 72.1% against 73.3%); after two, the rehearsal search ends on the verified search's reading and score in 89 minutes against 4.3 hours (log entry 143).
- **Length batching** (`sort_episodes: true`): fit and selection episodes batched by length; only the order of additions changes. Accuracy under the true reading within 0.1 points on all three development pairs, a main-size fit 17% faster (log entry 144).
- **Exact speed-ups and memory** (log entries 143-144, each checked bit for bit on the GPU): at most one kept fit beside the pass's own and the allocator's cache released; the scoring stage reuses the search's fits and prepared pieces; one decoding pass per fit's scores; no per-sentence reads off the GPU; per-block loop bounds; merged fact-matrix products; each batch run to its own longest episode; loop weights only at loops; 8-bit change tables. Searches run alone on the machine (another job on the processor slowed a main-size pass by a third).
- **Each world's symmetry group is computed once per process** (`grounding.sim.symmetry.automorphisms`), exact: scoring a pair had computed it two or three times, which made the smoke test crawl.
- **The transposition table** lists the main-condition worlds only: the retired diamond rehearsal world and the no-bead world are dropped, and "smaller" is named "no pear" (also overlap level 3's language world).
- **The co-occurrence control** runs on every pair of the 15 conditions in which H2 is tested (322 pairs), not on the H4 conditions, which no test uses it for.
- **The state-vector world model** keeps `configs/state-frame-model.yaml` unchanged: the grid model's speed settings were validated on grid video only.

