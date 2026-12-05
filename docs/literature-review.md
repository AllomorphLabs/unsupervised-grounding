# Literature and novelty check (phase 2)

Phase 2 of the [proposal](proposal.md)'s work plan. **Gate:** the design is confirmed as novel,
or adjusted.

**Status:** complete (30 November). The gate is met: the design was adjusted, and the proposal
revised to match. All 42 sources have been read beyond their abstracts, quoted from their own text
(Social-JEPA, source 31, was withdrawn and couldn't be); the tracker shows how much of each was read,
and "How the review was done" below records the method.

## What this check is for

The proposal claims that no earlier work combines three things:

1. a controlled world with ground-truth scoring;
2. alignment of a form-only language model with a separately trained perceiving model, with no
   paired data;
3. predictions, registered in advance, of which errors must remain, derived from the world's
   symmetries.

The check looks for work that already does any two of these, or all three, and for work that
changes how the project should be designed or argued. It also covers the method the pilot
adopted (decipherment), which the original proposal didn't cite.

**How sources are judged.** Each source gets a *threat to novelty*:

- **High:** already does what we claim is new.
- **Medium:** does part of it, so we have to state the difference carefully.
- **Low:** related, and worth citing.
- **None:** background only.

Each source also gets a list of *design consequences*: anything that should change the plan.

**Rules.** Only sources that were found and checked are listed. Claims about a paper come from its
abstract or text, not from memory. A source that hasn't been read beyond its abstract is marked
that way.

## Tracker

| # | Source | Area | Read | Threat | Notes |
|---|---|---|---|---|---|
| 1 | [Syrota, Lopez i Serrano, Franck & Hauberg (2026), Identifiable alignment of unpaired representations](https://arxiv.org/abs/2611.11460), NeurIPS 2026 (per arXiv comments) | Identifiability of unpaired alignment | Read in full, including appendices | **Medium-high** | Proves unpaired alignment is identifiable **if and only if** the data distribution breaks every symmetry of the data manifold, up to its automorphisms. This is the theoretical core of H3, stated formally. The appendices confirm the gaps we rely on: one modality, static data, no graded result for near-symmetries, no partial overlap of concepts. See notes. |
| 2 | [Goldwasser, Gruber, Kalai & Paradise (2023), A Theory of Unsupervised Translation Motivated by Understanding Animal Communication](https://arxiv.org/abs/2211.11081), NeurIPS 2023 | Theory of unsupervised translation | Sections 2-4 now in full, verbatim from the raw text; earlier the introduction and appendices C-F ([report](literature/reports/02-goldwasser-2023.md)) | Low | Proves error bounds for unsupervised translation that depend on sample count, agreement on shared facts, language complexity and description length. **Overlap is one-sided:** the source world is an unknown subset of the target's (r ≤ n), and the target "need not be expressible" in the source; the case where **each side has things the other lacks**, and a sweep of how far the worlds diverge, aren't treated. So H4's two-sided partial-overlap test stays open. No symmetry or automorphism treatment; leftover error is put down informally to ambiguities ("multiple triangles"), with a thresholded definition of "plausible ambiguities" (Def. A.1), not graded or measured. Bounds cover the overall error, not which items are confused. |
| 3 | [Maniparambil et al. (2024), Do Vision and Language Encoders Represent the World Similarly?](https://arxiv.org/abs/2401.05224), CVPR 2024 | Blind vision-language matching | Full text; every quote verified verbatim against the raw arXiv text ([report](literature/reports/03-maniparambil-2024.md)) | Low | **Uses pairs:** its seeded QAP matching starts from "a base set of image-caption representations pairs" (320 seeds for 500 queries), and its baselines are fitted on the same pairs. Mismatches are shown only as anecdotes (a table of five near-misses); no prediction of which items get confused, no symmetry analysis. Cited in the proposal's table of related work. |
| 4 | [Levy, Paradise, Carmeli, Meir, Goldwasser & Belinkov (2025), Unsupervised Translation of Emergent Communication](https://arxiv.org/abs/2502.07552), AAAI 2025 | Unsupervised translation, emergent language | Full text with appendices, verbatim from the raw text ([report](literature/reports/04-levy-2025.md)) | Low | Translates emergent-game messages into English with no paired data in the translator, but with **pretrained weights on both sides** (an ImageNet ResNet and a pretrained XLM), scored against image captions rather than a known mapping. Quality varies by game and by seed, with "near-zero correlation" between seeds, not traced to any property of the data; "message collapse" noted. No symmetry or partial-overlap analysis. Lists scratch-trained modules as future work: the project's no-pretraining rule is a real difference. Relevant to the H4 sweep and to idea 2 on the website. |
| 5 | [Baevski, Hsu, Conneau & Auli (2021), Unsupervised Speech Recognition (wav2vec-U)](https://arxiv.org/abs/2105.11084), NeurIPS 2021 | Unpaired alignment across modalities | Full text, verbatim from the raw text; figures from captions ([report](literature/reports/05-baevski-2021.md)) | Low | Learns speech-to-phoneme mapping adversarially with no paired audio and text, and selects hyperparameters with an unsupervised metric. But labelled supervision enters elsewhere: the speech features are pretrained wav2vec 2.0, the feature layer was chosen with supervised phoneme probes, and the text side needs a lexicon-based phonemiser. No per-phoneme confusion analysis, no symmetry discussion. The strongest real-world case of aligning two unpaired streams, with weaker "unsupervised" than the project's. |
| 6 | [Bruce et al. (2024), Genie: Generative Interactive Environments](https://arxiv.org/abs/2402.15391), ICML 2024 | World models from unlabelled video | Full text, latent action model and tokenizer in detail, verbatim from the raw text; figures from captions ([report](literature/reports/06-genie-2024.md)) | None-low | Learns a small discrete set of latent actions from unlabelled video, with no action labels in training; pairs appear only in one downstream test, where about 200 labelled expert samples map latent actions to real ones. Says nothing about latent actions being interchangeable or identified only up to relabelling, nor about partial overlap. Background for the observation stream's world model. |
| 7 | [Valevski, Leviathan, Arar & Fruchter (2024), Diffusion Models Are Real-Time Game Engines (GameNGen)](https://arxiv.org/abs/2408.14837), ICLR 2025 | Neural game engines | Full text, verbatim from the raw text; tables garbled in extraction ([report](literature/reports/07-valevski-2024.md)) | None | A world model of DOOM: next-frame prediction from past frames plus the actions of an RL agent's play, starting from pretrained Stable Diffusion. No alignment. Failure modes that bear on the project's frame model: drift within 20-30 steps (eased by noise augmentation), about 3 seconds of memory, hidden state guessed by heuristics, errors in parts of the game the training play didn't explore. |
| 8 | [Locatello et al. (2019), Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://arxiv.org/abs/1811.12359), ICML 2019 | Identifiability | Full text, verbatim from the raw text ([report](literature/reports/08-locatello-2019.md)) | None | Proves that unsupervised disentanglement is impossible without inductive biases on both models and data; labels are used only for model selection and scoring. Background for why the project needs a structural bias: the world's dynamics, which pin meaning down only up to symmetry. |
| 9 | [Alvarez-Melis & Jaakkola (2018), Gromov-Wasserstein Alignment of Word Embedding Spaces](https://aclanthology.org/D18-1214/), EMNLP 2018 | Unsupervised word translation | Full text (PDF), verbatim from the raw text; tables garbled in extraction ([report](literature/reports/09-alvarez-melis-2018.md)) | None | Unsupervised word translation by Gromov-Wasserstein matching of within-language distances; dictionaries only for scoring, hyperparameters by a fixed rule and the unsupervised objective. Gave "poor results" when the two distance matrices were on different scales, until normalised; harder for EN-RU and non-comparable corpora. No symmetry or error analysis. The pilot's Gromov-Wasserstein matching stayed at chance (decision 16). |
| 10 | [Schnaus, Dagès, Cremers, Wang & Isola (2026), Shared Geometry As A Rosetta Stone: Cross-Modal Alignment Without Paired Data](https://arxiv.org/abs/2610.09411), preprint (v3, 3 Nov 2026) | Blind vision-language matching | Full text; every quote verified verbatim against the raw arXiv text ([report](literature/reports/10-schnaus-2026-rosetta.md)) | Medium | **Fully unpaired:** the aligner is "fitted exclusively on the disjoint unimodal embeddings… with no validation-based model selection. The same hyperparameters are used for all experiments"; pairs only score the result, plus an optional 0-100-pair extension. Starts from a coarse cluster matching (no pairs), then Wasserstein Procrustes. So unpaired cross-modal alignment on real data (claim 2) has precedent. No controlled world, confusions only as anecdotes (one figure), no symmetry analysis: "isometry" appears only as background. Cited in the proposal. |
| 11 | [Gröger, Wen & Brbić (2026), Revisiting the Platonic Representation Hypothesis: An Aristotelian View](https://arxiv.org/abs/2602.14486), ICML 2026 | Platonic hypothesis | Full text, appendix E.10 only, verbatim from the raw text ([report](literature/reports/11-groger-2026.md)) | None | Supports the proposal's sentence with one caveat: its calibration corrects for model width and depth (a layer-pair search), not "model scale" in general, and the authors say their view "refines rather than refutes" the Platonic hypothesis. Every metric compares paired samples. Wording fix included in proposal edit 14. |
| 12 | [You, Jang, Mo & Jung (2026), What Converges in the Platonic Representation Hypothesis? Structure over Geometry](https://arxiv.org/abs/2609.27252), preprint | Platonic hypothesis | Full text with appendices, verbatim from the raw text; figures from captions ([report](literature/reports/12-you-2026.md)) | None | Supports the proposal's sentence: "relational convergence extends beyond local neighborhoods to global spanning structure, whereas metric geometry exhibits substantially weaker convergence". Compares the same samples in both models; nothing on symmetries, which items fail to align, or partial overlap. |
| 13 | [Vafa, Chen, Rambachan, Kleinberg & Mullainathan (2024), Evaluating the World Model Implicit in a Generative Model](https://arxiv.org/abs/2406.03689), NeurIPS 2024 | World models in sequence models (H1) | Main text and appendices C-E, verbatim from the raw text; appendices A, B, F, G not read ([report](literature/reports/13-vafa-2024.md)) | Low (credit owed) | **Its compression and distinction metrics are the project's H1 continuation test.** Compression: two prefixes reaching the same true state should accept the same continuations (any violating sample fails). Distinction: two different states should differ on the continuations that truly tell them apart (recall and precision against the true boundary). Both use a probability threshold ε that trades precision against recall, and need a deterministic, queryable DFA; "Our primary limitation is the focus on DFAs". Next-token checks can pass while these fail. The proposal cites this paper only for misleading probes and presents the continuation test as its own addition, so it should credit Vafa et al. as the source and say what it adapts: random dynamics (no DFA), graded rates rather than set membership. See proposal edit 13. |
| 14 | [Nanda, Lee & Wattenberg (2023), Emergent Linear Representations in World Models of Self-Supervised Sequence Models](https://arxiv.org/abs/2309.00941), BlackboxNLP 2023 | World models in sequence models (H1) | Full text, verbatim from the raw text; figures not seen ([report](literature/reports/14-nanda-2023.md)) | None | Othello models encode the board linearly in a player-relative frame ("mine"/"theirs"), found with supervised probes on the true board state and confirmed by interventions. No cross-model alignment. Already cited in the proposal for probes missing a world model stored in a different frame; the text supports that use. |
| 15 | [Luo, Cao & Barzilay (2019), Neural Decipherment via Minimum-Cost Flow: from Ugaritic to Linear B](https://aclanthology.org/P19-1303/), ACL 2019 | Decipherment | Full text (PDF), verbatim from the raw text; figures from captions ([report](literature/reports/15-luo-2019.md)) | None | Deciphers lost scripts with no seed pairs, but assumes a historically related known language, a known-side list of words (cognates only, in the noiseless setting) and a hand-set flow demand; how other hyperparameters were chosen isn't stated. No error analysis, symmetry discussion or overlap sweep. A useful contrast: the project's decipherment assumes no related language at all. |
| 16 | [Narayanan & Shmatikov (2009), De-anonymizing Social Networks](https://arxiv.org/abs/0903.3276), IEEE S&P 2009 | Graph alignment | Full text (PDF), verbatim from the raw text; figure data not readable ([report](literature/reports/16-narayanan-2009.md)) | Low | Re-identifies nodes across two overlapping social networks by propagating from 30-150 known seed pairs, so the matching is seeded, not unpaired. Bears loosely on H3 and H4 (structurally indistinguishable nodes; partial overlap of the two graphs); see the report. |
| 17 | [Feng, Ma, Liu & Luo (2019), Unsupervised Image Captioning](https://arxiv.org/abs/1811.10787), CVPR 2019 | Unpaired image-text | Full text, verbatim from the raw text ([report](literature/reports/17-feng-2019.md)) | None | Captions images with no image-caption pairs, but bridges the two sides with a pretrained, supervised OpenImages object detector and a shared vocabulary of object names, "the only bridge between images and sentences". That is supervision the project avoids. No confusion, symmetry or overlap analysis. |
| 18 | [Sharma et al. (2024), Contextual and combinatorial structure in sperm whale vocalisations](https://www.nature.com/articles/s41467-024-47221-8), Nature Communications | Animal communication | Full open-access article and Methods, verbatim from the raw text; supplementary information not read ([report](literature/reports/18-sharma-2024.md)) | None | Finds combinatorial structure in sperm whale codas (rhythm, tempo, rubato, ornamentation). It studies "the basic structural elements, and not the semantics", says grounding meaning "requires interactive playback experiments", and never mentions unsupervised translation. Background for why translation without parallel data matters, not a source on translation itself. |
| 19 | [Xu & Kanan (2026), More Data Cannot Break a Symmetry: Identifiability by Design](https://arxiv.org/abs/2608.27651), preprint (27 Aug 2026) | Symmetry-limited alignment, experiments | Full text (HTML), figures not viewed | **Medium-high** | Gromov-Wasserstein alignment over permutations, between two systems' responses to the *same* stimuli. Theorem: the correspondence is identifiable "at best up to an orbit of Aut(D1), irrespective of sample size or optimiser". They credit this invariance to Demetci et al. (2024). Their contribution is a design-time check plus an intervention: replacing a symmetric colour ring with a set chosen to break symmetry cuts catastrophic failures from 75.3% to 2.2% across 93 vision-model representations. **The closest experimental precedent for H3.** See notes for the differences. |
| 20 | [Mollo & Millière (2023, rev. 2025), The Vector Grounding Problem](https://arxiv.org/abs/2304.01481), Philosophy and the Mind Sciences (accepted) | Philosophy of grounding | Full text (latest version), verbatim from the raw text ([report](literature/reports/20-mollo-milliere-2023.md)) | None | Philosophy: distinguishes kinds of grounding and argues which a text-only model can have; see the report for what bears on whether alignment with a perceiving model, with no paired data, would count as referential grounding. |
| 21 | [Wu et al. (2025), The Mechanistic Emergence of Symbol Grounding in Language Models](https://arxiv.org/abs/2510.13796), ICML 2026 | Grounding in language models | Main text, verbatim from the raw text; appendices as headings only ([report](literature/reports/21-wu-2025.md)) | None | Studies symbol grounding inside one model, whose environment and language tokens co-occur in the same training sequences, on real corpora (CHILDES, Visual Dialog). No simulated world with ground truth, no two separately trained models, no alignment step, no symmetry or partial-overlap analysis. |
| 22 | [Merrill, Goldberg, Schwartz & Smith (2021), Provable Limitations of Acquiring Meaning from Ungrounded Form](https://aclanthology.org/2021.tacl-1.62), TACL | Theory of meaning from form | Full text (TACL PDF) with appendices A-C, verbatim from the raw text; code figures from captions ([report](literature/reports/22-merrill-2021.md)) | None | Pure theory: with an oracle giving only form-to-form semantic equivalence ("assertions"), meaning can be emulated for some languages but provably not for others. No models, data or alignment. |
| 23 | [Schmidt & Jiang (2024), Learning to Act without Actions (LAPO)](https://arxiv.org/abs/2312.10812), ICLR 2024 | Latent actions from video | Full text, verbatim from the raw text; figures from captions ([report](literature/reports/23-schmidt-jiang-2024.md)) | None | Learns latent actions from unlabelled video with inverse and forward dynamics models; about 200-256 labelled transitions (or online interaction) later map them to real actions. No identifiability or symmetry analysis, no partial overlap. |
| 24 | [Hyvärinen, Khemakhem & Monti (2024), Identifiability of latent-variable and structural-equation models: from linear to nonlinear](https://arxiv.org/abs/2302.02672), Annals of the Institute of Statistical Mathematics | Identifiability | Sections 1, 2, 5 and 7 in full, 3, 4 and 6 skimmed, verbatim from the raw text ([report](literature/reports/24-hyvarinen-2024.md)) | None | Review of identifiability. Without time structure, nonlinear ICA is unidentifiable; temporal dependence, non-stationarity or auxiliary variables make it identifiable, leaving only generic ambiguities: permutation, scaling and component-wise transforms. Supports, in general form, the project's view that dynamics pin meaning down; but its ambiguities aren't automorphisms of a world's dynamics, and it has nothing on which items get confused, near-symmetries or partial overlap. |
| 25 | [Schnaus, Araslanov & Cremers (2025), It's a (Blind) Match! Towards Vision-Language Correspondence without Parallel Data](https://arxiv.org/abs/2503.24129), CVPR 2025 | Blind vision-language matching | Main text and appendices C-G; every quote verified verbatim against the raw arXiv text ([report](literature/reports/25-schnaus-2025-blind-match.md)) | Medium | Already the proposal's closest comparison. One embedding per class per modality, matched as a quadratic assignment problem (Gromov-Wasserstein distortion) with a new solver. At 10 classes most model pairs beat 10% chance, and the best reach 80-100%. Accuracy falls as the number of classes grows. Some classes "cannot be matched reliably" because the two modalities represent them differently. Symmetry gets one sentence: matching "may be ambiguous due to multiple (equivalent) local minima". No confusion analysis, no synthetic world, all models pretrained. The appendices add no per-class confusion analysis, no prediction of which classes get confused and no partial overlap; symmetry gets one sentence in the whole paper ("vision-language matching may be ambiguous due to multiple (equivalent) local minima"). The matching uses no pairs, but **the true correspondence is used around it**: class labels define the vision-side units, the class subsets of Sec. 5.2 are chosen by a score (Eq. 11) that uses the same index on both sides, i.e. the true class-to-name correspondence, and two design choices (Gromov-Wasserstein over CKA, the ImageNet-100 prompts) were made by looking at accuracy. It names no confused classes, only that "some categories adversely affect the matching". |
| 26 | [Demetci, Tran, Redko & Singh (2024), Breaking isometric ties and introducing priors in Gromov-Wasserstein distances](https://proceedings.mlr.press/v238/demetci24a.html), AISTATS 2024 | Symmetry-limited alignment, theory | Full text (PMLR PDF) ([report](literature/reports/26-demetci-2024.md)) | Low | Gromov-Wasserstein's tied solutions form an infinite family of isometries; its augmented version's zero-cost set is a permutation composed with a symmetric orthogonal map (Thm 1, under full-rank and distinct-singular-value assumptions). The tie-breaking feature term compares raw values and needs no pairs, but the authors tune hyperparameters on ground-truth matches. No measure of how strongly a tie is broken, no graded prediction. Xu & Kanan (19) credit the invariance to this paper. |
| 27 | [Pashakhanloo & Zavatone-Veth (2026), Stimulus symmetries can confound representational similarity analyses](https://arxiv.org/abs/2605.21324), preprint | Symmetry and representation comparison | Full text and appendices A-G, verbatim from the raw text (tier 2 completed the tier 1 reading, whose first version contained two quotes not in the paper; both replaced) ([report](literature/reports/27-pashakhanloo-2026.md)) | Low | Not about alignment. A group acting on the stimuli that leaves their distribution unchanged lets equally good codes differ by a "gauge" that changes RSM and CKA similarity (§3.1-3.3); closed-form for a toy model, shown after the fact in trained networks. When the task breaks the symmetry, "the gauge is fixed by the task structure" (§3.2); approximate symmetry is only discussed qualitatively. Bears on H1: comparisons of representations should use symmetry-invariant measures, as §8 recommends. Our probes and continuation test don't use RSM or CKA. The appendices add: kernel alignment between two RSMs is also gauge-dependent (A.4), and the Cui et al. (2022) deconfounding can't remove gauge dependence (E). No experiment on symmetry breaking, graded symmetry or violation rate anywhere. |
| 28 | [Jha, Zhang, Shmatikov & Morris (2025), Harnessing the Universal Geometry of Embeddings (vec2vec)](https://arxiv.org/abs/2505.12540), NeurIPS 2025 | Unpaired embedding translation | Full text; every quote verified verbatim against the raw arXiv text ([report](literature/reports/28-jha-2025-vec2vec.md)) | Low | Trains on disjoint, unpaired sets with adversarial and cycle losses; pairs score the result. It selects "the best of multiple initializations" without saying how, so whether pairs enter that choice is unclear (Appendix E's "80% top-1" is a convergence threshold over 15 seeds, not stated as the selection rule). Mainly text to text, with a preliminary text-to-CLIP test on MS COCO (Appendix D). No symmetry, per-item confusion or partial-overlap analysis. It failed on the pilot's frames-to-frames control (decision 16). |
| 29 | [Liang, Jordan & Klein (2009), Learning Semantic Correspondences with Less Supervision](https://aclanthology.org/P09-1011/), ACL 2009 | Grounded language learning with EM | Full text (PDF), verbatim from the raw text ([report](literature/reports/29-liang-2009.md)) | Low (method only) | **Pairs text with world state at the scenario level** (a game, a city-and-date forecast); only the alignment of sentences to records within a scenario is learned. The project's decipherment builds on this generative model but pairs nothing: its two streams come from independent episodes. |
| 30 | [Ravindran & Barto (2003), SMDP Homomorphisms: An Algebraic Approach to Abstraction in Semi-Markov Decision Processes](https://ijcai.org/proceedings/2003/144), IJCAI 2003, pp. 1011-1017; see also [Ravindran's thesis (UMass Amherst, 2004)](https://all.cs.umass.edu/pubs/2004/ravindran_thesis04.pdf) | Symmetries of transition systems | IJCAI paper in full; thesis sections on MDP homomorphisms, symmetry groups, permutation automorphisms and approximate homomorphisms (4.3), verbatim from the raw text; some formulas garbled ([report](literature/reports/30-ravindran-barto-2003.md)) | None (definition source) | **The project's definition of an automorphism is exactly theirs:** a relabelling that preserves the transition probabilities, P(s, a, s') = P(f(s), g_s(a), f(s')); the automorphisms form "the symmetry group of M", and "object interchangeability" counts as a symmetry like a reflection. The proposal already cites this. Their *approximate* symmetry is a worst-case bound (the largest gap in block transition probabilities and rewards), not a rate of disagreement over trajectories, and is not related to any confusion. So the project's violation rate, and confusion graded by it, have no precedent here. |
| 31 | Social-JEPA: Emergent Geometric Isomorphism (2026), [arXiv 2603.02263](https://arxiv.org/abs/2603.02263) | Aligning world models | Abstract only: **withdrawn from arXiv** (all three versions; the full text returns 404) ([report](literature/reports/31-social-jepa-2026.md)) | None (withdrawn) | The abstract says agents learning world models from different viewpoints of the same environment end up with latent spaces related by an "approximate linear isometry"; how the map is fitted isn't stated. Withdrawn, so its claims can't be checked or relied on. |
| 32 | NeurIPS pre-registration workshops: [2020](https://neurips.cc/virtual/2020/workshop/16158) and [2021](https://neurips.cc/virtual/2021/workshop/21885) | Pre-registration in ML | Workshop pages and calls for papers, verbatim from the raw text; no summary paper found ([report](literature/reports/32-neurips-prereg.md)) | None | **What the NeurIPS trials required:** a short (4-5 page) proposal with the full experimental protocol and no results, peer-reviewed and accepted before the experiments; then a results paper, checked for a "good-faith attempt" to follow the protocol and published in PMLR whatever the outcome. No timestamped registry or fixed numerical thresholds were required; the project's pre-registration goes further on both. |
| 33 | [van Miltenburg et al. (2021), Preregistering NLP Research](https://arxiv.org/abs/2103.06944) | Pre-registration in ML | Full text (arXiv v2) with Appendix A, verbatim from the raw text; the NAACL 2021 version not read ([report](literature/reports/33-van-miltenburg-2021.md)) | None | Recommends what an NLP pre-registration should state, with question lists (Appendix A.3 for engineering experiments: libraries, hardware, parameter settings, data splits, metric configuration). Says nothing on seeds, compute budgets or the unit of analysis, which the project's pre-registration covers anyway. A checklist for drafting it. |
| 34 | [Balestriero & LeCun (2026), Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302), preprint | Identifiability across modalities | Full text, verbatim from the raw text ([report](literature/reports/34-balestriero-lecun-2026.md)) | Medium | Found in the final novelty sweep. Proves that JEPAs trained separately on different modalities learn "the same representation up to one rotation whenever their positive pairs are two observations of one scene"; no cross-modal pairs in the theorem. A cross-modal version of the identifiability limit, but for joint-embedding objectives only (next-token prediction is "a prediction to test rather than a corollary"), up to a continuous rotation, not a world's discrete symmetries; nothing on which items get confused, near-symmetries or partial overlap. Most experiments use pairs; the pair-free test trains its text model on image-caption groupings. Cited in the proposal (edit 17). |
| 35 | [Roads & Love (2020), Learning as the Unsupervised Alignment of Conceptual Systems](https://arxiv.org/abs/1906.09012) | Unpaired alignment across modalities | Full text, verbatim ([sweep note](literature/searches/novelty-sweep-confusions.md)) | Low | Aligns text, image and audio concept embeddings with no pairs; the true mapping only scores. Reports structured "sensible mistakes" (within-group misalignments far better than across-group) and that when all concepts are equally similar there is "no way to map concepts in one system to another". Confusions observed, not predicted from symmetries; real data, no controlled world. Cited in the proposal (edit 17). |
| 36 | [Pickett, Nain, Modayil & Jones (2024), The Ungrounded Alignment Problem](https://arxiv.org/abs/2408.04242) | Unpaired alignment, images to letters | Full text and appendices, verbatim ([search note](literature/searches/emergent-communication-translation.md)) | Low | Learns to read character images with no labels, using a fixed English letter-pair table counted from the same Wikipedia text that produced the images (one shared corpus, not independent streams). Notes after the fact that "there is nothing to break the symmetry between l and h". A near-symmetry confusion observed, not predicted or graded; no partial overlap. Cited in the proposal (edit 17). |
| 37 | [Balestriero & LeCun (2026b), Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data](https://arxiv.org/abs/2611.41696), preprint (30 November 2026) | Identifiability across modalities; few-pair alignment | Full text and appendices, verbatim from the PDF ([report](literature/reports/37-balestriero-lecun-2026b.md)) | Low (sharpens the project's case) | The sequel to source 34. A frozen encoder of one modality caps how well any text encoder can align with it, views reaching the cap exist for every such encoder, and one linear map fitted on as few as 10 pairs then aligns them. Every result uses pairs: "Without any pair, distribution matching alone barely aligns the unlabeled samples of the two modalities" (retrieval R@1 at most .003 outside photographs). The ambiguity it treats is continuous (the part of a rotation that few pairs leave open); no discrete symmetries, no predicted confusions. Its Theorem 1(ii) splits misalignment into each side's nuisance and the shared world, and "the ceiling drops through b" when one modality sees only part of the world, the counterpart of scoring overlap on shared facts (H4). Cited in the proposal (edit 19). |
| 38 | [Hyvärinen & Oja (2000), Independent Component Analysis: Algorithms and Applications](https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf), *Neural Networks* 13(4-5) | Identifiability up to a group | Full text (authors' preprint), verbatim ([report](literature/reports/38-hyvarinen-oja-2000.md)) | Low (precedent for the exact-symmetry principle) | ICA is identifiable only up to the order, sign and scale of its components, and with Gaussian components only up to rotation. No near-ambiguities, no predicted confusions. Added after an independent review (2 December). |
| 39 | [Khemakhem, Kingma, Monti & Hyvärinen (2020), Variational Autoencoders and Nonlinear ICA: A Unifying Framework](https://arxiv.org/abs/1907.04809), AISTATS 2020 | Identifiability up to a group | Full text, verbatim ([report](literature/reports/39-khemakhem-2020.md)) | Low | Identifiability defined as recovery up to an equivalence class; with an auxiliary variable, latents recovered up to permutation and pointwise transforms. The permutation is undone in evaluation, not predicted. A corrigendum withdraws the discrete-data claim. Added after the review. |
| 40 | [Ferns, Panangaden & Precup (2004), Metrics for Finite Markov Decision Processes](https://arxiv.org/abs/1207.4114), UAI 2004 | Graded equivalence in MDPs | Full text, verbatim ([report](literature/reports/40-ferns-2004.md)) | Low | Bisimulation metrics: distances between states that grade exact bisimulation by differences between transition distributions, bounding value differences. Not relabellings, not learning or confusion. The violation rate shares the idea of grading an exact equivalence, but measures a relabelling, not a distance between states. Added after the review. |
| 41 | [Ravindran & Barto (2004), Approximate Homomorphisms: A Framework for Non-exact Minimization in Markov Decision Processes](https://all.cs.umass.edu/pubs/2004/ravindran_b_KBCS04.pdf), KBCS 2004 | Graded equivalence in MDPs | Full text, verbatim ([report](literature/reports/41-ravindran-barto-2004.md)) | Low | Approximate MDP homomorphisms scored by a worst-case block transition discrepancy (with rewards), bounding value loss. Approximate symmetry only as motivation; no confusion or identifiability. Added after the review. |
| 42 | [Wang, Walters & Yu (2022), Approximately Equivariant Networks for Imperfectly Symmetric Dynamics](https://arxiv.org/abs/2201.11969), ICML 2022 | Approximate symmetry in dynamics | Full text, verbatim ([report](literature/reports/42-wang-2022.md)) | Low | A formal ε-approximate equivariance for dynamics and graded symmetry breaking in data, used as an inductive bias for forecasting continuous fields. Nothing on identifiability, confusion or unpaired alignment. Added after the review. |

## Notes by area

### 1. Symmetry limits unpaired alignment: now established (19, 1, 26, 27)

The idea at the centre of H3 is that unpaired alignment can only work up to the world's
symmetries. Four recent papers say this, two of them formally:

- **Syrota et al. (2026)** prove that aligning two models of the same data without pairs is
  identifiable *if and only if* the data distribution breaks every symmetry of the data manifold.
  The leftover ambiguity is exactly the data's automorphisms. Their real-data failures are mirror
  images: on CelebA, "the maps send faces to their mirror images". They also show that symmetry
  breaking holds *generically*, so exact symmetries are rare in natural data.
- **Xu & Kanan (2026)** state and test the same principle for comparing representations: the
  correspondence is identifiable "at best up to an orbit of Aut(D1)". They also show that more
  restarts don't help (a 64× restart budget leaves a symmetric ring unmoved), and that designing
  stimuli to break the symmetry cuts catastrophic failures from 75% to 2%.
- **Demetci et al. (2024)** and **Pashakhanloo & Zavatone-Veth (2026)** describe the same kind of
  ties for Gromov-Wasserstein matching and for similarity analyses.

**What this means for us.** The proposal must no longer present "meaning up to symmetry" as an
idea we bring to the field. It's now a theorem in a closely related setting. That strengthens the
project rather than weakening it: H3 becomes a test of whether an established principle carries
over to a setting it hasn't been tested in. Each of these papers differs from ours in the same
ways:

| | Syrota et al. (2026) | Xu & Kanan (2026) | Project 01 |
|---|---|---|---|
| What is aligned | Two models of the **same data** | Two systems' responses to the **same stimuli** | A language model and a perceiving model trained on **different, independent streams** |
| Do the inputs correspond? | Same data manifold | Same stimuli | No shared items, episodes or timing |
| Source of the symmetry | Geometry of a static data manifold | Geometry of a static stimulus set | Dynamics of a world: relabellings that commute with stepping |
| Language involved? | No | No | Yes: a form-only language model trained from scratch |
| Predictions registered in advance? | No | No (a design-time check) | Yes |
| Swap rates across independent samples | No | No (solver restarts only) | Yes, tested for equivalence to 50% |
| Near-symmetries scored and ranked | No | Partly, without calibration | Yes, violation rate against confusion rate |
| Model-attributable errors beyond the symmetries | Not separated | Not separated | Yes, via the objective diagnostic and the noise floor |

One point matters for H3 directly. Syrota et al.'s theorem assumes both models are smooth,
invertible maps of the *same* data manifold. Language and perception break that assumption,
since they share a world but not their data. So whether errors in our setting follow the
symmetries *exactly* is a real empirical question, not a corollary. If they don't, that's the
second row of the proposal's outcomes table, and the theorem's assumptions tell us where to look.

**What the appendices of Syrota et al. add.** Checked against the full paper (arXiv v1):

- **The setting is one modality, by design.** Both models must be smooth charts of one shared
  data manifold. The two samples can be disjoint (lung-cell models trained on different cells),
  but they come from the same data-generating process. The paper calls this "the case to settle
  first" and leaves other cases as "an open problem". Two streams in different modalities, sharing
  only a world, fall outside the theorem.
- **No dynamics.** A symmetry is a distance-preserving map of the data manifold that keeps its
  probability distribution unchanged. Nothing involves time, sequences or transitions.
- **Near-symmetries are qualitative only.** Their one case is the CelebA left-right flip, which
  "nearly preserves" the distribution of faces (Appendix E.5). 7 of 35 draws failed with their
  method, and 10 of 35 with plain Gromov-Wasserstein matching, and every failure was a mirror
  alignment. They don't compare that rate with any expected value or relate it to how nearly the
  flip holds. Their error bounds (Proposition B.15) depend on a "margin" between points' local
  distance profiles, not on how nearly a symmetry holds, and they're not evaluated because the
  constants are unknown. So a graded prediction (violation rate against confusion rate) is still
  open.
- **A warning for our symmetry-breaking tests.** Appendix C shows that breaking every symmetry
  isn't always enough in practice. A world can have no exact symmetry yet still contain distinct
  points that look identical to the matching method, so recovery can still fail. In our terms, a
  symmetry broken only slightly may leave a near-symmetry, and its confusion, in place. The
  pre-registration should state how strongly each symmetry is broken, measured by violation rate,
  rather than only *that* it is broken.
- **Their "overlap" sweep is about shared samples, not shared concepts.** Figure 6 varies the share
  of images both samples contain (0 to 100%). The theory assumes full support on both sides, so
  partial overlap of what the two sides can describe, our H4, isn't covered.
- **No language, no cross-modal experiments.** Experiments are on a sphere, image VAEs (MNIST,
  FashionMNIST, CelebA) and single-cell models.

### 2. Blind cross-modal matching on real data (25, 10, 3, 28)

Maniparambil et al. (2024), Schnaus et al. (2025), Schnaus et al. (2026, "Rosetta") and Jha et
al. (2025) show that independently trained vision and language encoders, or two text encoders,
can be matched with few or no pairs. All of them use large pretrained models on real data, so
nobody knows the true referents, the world's symmetries or the overlap between modalities. That
gap is exactly the proposal's motivation, and it still stands. Schnaus et al. (2025) mention
symmetry in one sentence and give no confusion analysis. Rosetta (2026) predicts *when*
alignment works from geometric metrics, not *which* errors remain. The proposal should cite
Maniparambil et al. (2024) and Schnaus et al. (2026). It currently cites neither.

### 3. The Platonic hypothesis is contested in 2026 (11, 12)

Gröger et al. (ICML 2026) show that the usual convergence measures are inflated by model scale.
After calibration, only local neighbourhood structure is shared across modalities. You et al.
(2026) argue that relational structure (which items relate to which) converges, while metric
geometry (distances) converges much less. Both fit what the pilot found: matching geometry
failed, and matching structure through dynamics worked. The proposal's Background section
describes the hypothesis without this debate. It should mention it, and point out that scoring
against ground truth sidesteps the problem of calibrating similarity measures.

### 4. Testing whether a model holds a world (13, 14, 27; bears on H1)

Vafa et al. (2024) show that models can pass next-token and probe tests while holding an
incoherent world model. Their tests ask whether states that should differ can be told apart by
some continuation, after the Myhill-Nerode theorem. Nanda et al. (2023) show that a linear probe
can fail just because the frame of reference is wrong: OthelloGPT's board is linear once it's
expressed as "mine" and "yours". The pilot hit both problems: probes read pair 0's summaries
well, and pair 1's language model stored objects in a form a straight line couldn't read
(entry 42). H1 currently relies on linear probes plus interventions. It would be stronger with a
test in the style of Vafa et al., which our simulator makes cheap, since every state is known.

### 5. Unpaired translation theory and overlap (2, 4, 18; bears on H4)

Goldwasser et al. (2023) predict that richer languages are easier to translate given common
ground. Their error bound has a floor that more data doesn't remove, coming from structural
ambiguities, which is the same idea as H3 seen from the theory side. They assume the target
contains the source, and they leave **partial overlap open**. The H4 overlap sweep measures
exactly that, so the proposal can claim it as a direct test of an open case. Levy et al. (2025)
translate languages that agents invent, without parallel data, and find that semantic diversity
helps. That's evidence for the "richer is easier" side of H4.

### 6. Decipherment and grounded language learning (15, 29; the method)

The method's lineage now has a neural branch (Luo et al. 2019) and a grounded branch (Liang et al.
2009, whose EM model maps each utterance to one record of a world state, like the pilot's word
model). Neither aligns two *learned* models, and neither works without scenario-level pairing.
The proposal should cite Liang et al. (2009) next to the decipherment papers.

### 7. World models from unlabelled video (6, 7, 23; the user's lead)

The Google DeepMind paper the user remembered is **Genie** (Bruce et al., 2024). It learns a
playable world model from unlabelled videos of 2D games, including a small discrete vocabulary
of *latent actions* discovered with no action labels. LAPO (Schmidt & Jiang, 2024) does the same
on Procgen and finds the latent actions mirror the true ones. GameNGen (Valevski et al., 2024)
learns DOOM as a neural game engine, but from recorded actions.

They matter to us in three ways:

1. They're the state of the art for the *watcher* side: models that learn a world's dynamics
   from observation alone. That's a pointer for the grid-video frame model in phase 3.
2. Latent actions are only defined up to relabelling: a model can't know which of its codes is
   "jump". That's the same identifiability limit, on the frame side alone. A small extension of
   our setup could test it.
3. Their worlds are real games with unknown symmetries. Ours are built so the symmetries are
   known. None of them aligns a world model with a language model.

### 8. Philosophy of grounding (20, 21, 22)

Mollo & Millière (2023, rev. 2025) separate kinds of "grounding" and argue that text-only models
may achieve the one that matters, referential grounding. Merrill et al. (2021) give a formal
limit on learning meaning from form alone, on the language side. Wu et al. (2025) show grounding
emerging in models that do see the environment. These help state precisely what H2 tests:
whether referential grounding can be *recovered* by matching to a perceiver. They don't overlap
with the method.

## Novelty assessment

**Provisional verdict: the design is still novel, but the framing needs adjusting.** Based on the
33 sources found so far:

- **No source does all three things** the proposal claims together: a controlled world with
  known answers; unpaired alignment of a form-only language model with a separately trained
  perceiver; and symmetry-derived predictions of the leftover errors, fixed in advance.
- **The principle behind H3 is no longer ours to claim.** Syrota et al. (2026) prove it for
  unimodal, static alignment, and Xu & Kanan (2026) test it experimentally on static stimuli,
  including deliberate symmetry breaking. The proposal's "Meaning up to symmetry" section and its
  "Relation to prior work" table must cite them and present H3 as testing the principle in a new
  setting: across modalities, through dynamics, with registered predictions, swap rates across
  independent pairs, and graded near-symmetries.
- **What stays new**, as far as this search found:
  1. Two streams that share a world but no data. Every alignment paper found aligns
     representations of the same items.
  2. Symmetries defined by dynamics (automorphisms of a transition system), not by the static
     geometry of a set of points.
  3. Registered predictions tested across independent pairs: equivalence of swap rates to 50%, a
     rank correlation for near-symmetries, and symmetry-breaking interventions on a world.
  4. A direct test of the partial-overlap case that Goldwasser et al. (2023) leave open (H4).
  5. Ground-truth scoring of a question that the blind-matching papers can only study on real
     data with unknown referents.

**After reading tier 1 in full** (the seven sources most likely to threaten the claim), the verdict
stands. Unpaired cross-modal alignment on real data now has a fully unpaired precedent (Schnaus et
al., 2026), so claim 2 alone isn't new; the proposal already says each ingredient has precedent.
None of the seven predicts which items get confused: the blind-matching papers show confusions
only as anecdotes, and Schnaus et al. (2025) give symmetry one sentence. Maniparambil et al. (2024)
turn out to use seed pairs. No change to the proposal is needed.

**After tier 2,** the verdict still stands, with one credit owed. Goldwasser et al. (2023) treat only
one-sided overlap (the source a subset of the target), so H4's two-sided case remains open.
Hyvärinen et al. (2024) support, in general form, the view that time structure pins down meaning,
with generic ambiguities rather than a world's automorphisms. But **the H1 continuation test is
Vafa et al.'s (2024) compression and distinction metrics, adapted** to random dynamics and graded
rates; the proposal presented it as its own addition and now credits them (proposal edit 13).

A source found later could still change the verdict; any new source is read the same way, and
added to the tracker.

## Proposed design adjustments

All nine are now in the proposal, whose second version was rewritten to include them; its section "How this proposal came to be" summarises them.

1. **Cite the new identifiability results and reframe H3** (Syrota et al. 2026; Xu & Kanan 2026;
   Demetci et al. 2024). H3 becomes a test, in a cross-modal and dynamic setting, of a principle
   now proven for static unimodal alignment. Make the point that the theorem's assumptions fail
   across modalities, so the result isn't a foregone conclusion.
2. **Add the 2026 blind-matching work** (Schnaus et al. 2026; Maniparambil et al. 2024) to
   "Relation to prior work".
3. **Mention the 2026 debate over the Platonic hypothesis** (Gröger et al.; You et al.) in the
   Background, and note that ground-truth scoring avoids the calibration problem.
4. **Strengthen H1** with a world-model test in the style of Vafa et al. (2024): do states that
   should differ lead to different continuations? This complements probes, which can over-report
   (Vafa et al.) or under-report (Nanda et al.; pilot entry 42).
5. **Frame H4 as the partial-overlap case** that Goldwasser et al. (2023) leave open, and cite
   Levy et al. (2025).
6. **Pre-register a symmetry-cost diagnostic for each world**, after Xu & Kanan's "catastrophic
   cost": how much a candidate relabelling costs under the dynamics, computed before any model is
   trained. It's close to our violation rate. It would give a second, independent prediction of
   which near-symmetries alignment will confuse.
7. **Cite the method's lineage** (Liang et al. 2009; Luo et al. 2019), **the formal home of the
   symmetry definition** (Ravindran & Barto 2003), and **precedents for pre-registration in ML**
   (the NeurIPS workshops of 2020 and 2021).
8. **Phase 3, the observation stream:** look at Genie and LAPO when designing the grid-video
   frame model. A possible extension is a latent-action condition that tests the same symmetry
   limit on the frame side alone.
9. **Register how strongly each symmetry is broken**, not only that it is broken. Following
   Syrota et al.'s Appendix C, a symmetry broken only slightly can leave a near-symmetry and its
   confusion in place. Each symmetry-breaking intervention should state its violation rate in
   advance, and the H3 prediction should depend on it.

## How the review was done

- **Reading:** each source read from its own full text against a fixed set of questions
  (`literature/brief.md`), with key passages quoted verbatim; reports in `literature/reports/`. Sources were read in three
  tiers by how far they could threaten the claim: tier 1 in full (3, 10, 25-28, 31), tier 2 by their
  relevant sections (2, 4, 6, 13-15, 21, 24, 29, and the rest of 27), tier 3 in full (5, 7-9, 11,
  12, 16-18, 20, 22, 23, 30, 32, 33).
- **Checking:** the first tier 1 reports were re-checked quote by quote against the full text (69
  of 84 quotes verbatim, 10 reworded, 5 not in the paper and replaced; two conclusions corrected).
- **The proposal's citations** were each checked against their source (`literature/citations/`,
  with `literature/citation-brief.md`); none was wrong, and the wording was tightened in proposal
  edits 14 and 16.
- **Searches:** equivalence testing for the swap-rate test (`literature/methods/`, 23 sources, which
  led to proposal edit 15); a final novelty sweep and an emergent-communication search
  (`literature/searches/`, 17 candidates), which added Balestriero & LeCun (2026), Roads & Love
  (2020) and Pickett et al. (2024) (proposal edit 17).

Nothing is outstanding.
