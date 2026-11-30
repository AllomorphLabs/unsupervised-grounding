# Source 28: vec2vec, unsupervised translation between text-embedding spaces

- **Read:** arXiv HTML full text including appendices A-H. Every quote was verified verbatim against the raw arXiv HTML text (downloaded directly, not through a summarising reader); see "Verification" at the end.
- **Version:** arXiv 2505.12540v4, 26 Jan 2026. The page states no venue (the brief gives NeurIPS 2025).

## What it does
It asks whether text embeddings can be translated from one encoder's vector space to another's with no paired data. An attacker holds embeddings from an unknown encoder and can query a different one (Section 2). The method (Section 3) uses an input adapter per space, a shared backbone and an output adapter per space, all MLPs with residual connections. It is trained with adversarial losses at embedding and latent level, reconstruction, cycle consistency and "vector space preservation". The paper frames this as evidence for a "Strong Platonic Representation Hypothesis".

## Data and pairing
- Modalities or data sources aligned: text embedding models (gtr, e5, gte, stella, granite, qwen) and the multimodal clip (Table 1). Text-to-text is the main case. Text-to-CLIP is a preliminary case (Table 4, Appendix D, MS COCO).
- Same data, different data, or different modalities? The two translators' inputs come from "two sets of embeddings generated from disjoint sets of 1 million 64-token sequences sampled from NQ" (Section 4.1; NQ is "a 2-million subset" for training). Both sides therefore use text from the same source, Natural Questions (Wikipedia), but disjoint sets. The encoders differ in architecture and pretraining (Section 2), and their pretraining data is not detailed. Evaluation also uses TweetTopic, a MIMIC subset and Enron emails.
- **Is any paired data used?**
  - Training of the translator: no. Disjoint sets, no correspondences.
  - Evaluation only: yes. Metrics need ground-truth pairs: "Let u_i = M_1(d_i) and v_i = M_2(d_i) denote the source and target embeddings of the same input d_i" (Section 4.2). MS COCO retrieval uses known caption-image pairs ("Each caption has a unique image", Appendix D).
  - Model or seed selection: "Due to GAN instability, we select the best of multiple initializations (see Appendix E)" (Section 4.1). The selection criterion is not stated anywhere in the text. Appendix E does not describe selection; it measures robustness over 15 seeds and defines convergence as "80% top-1 accuracy", a metric that needs ground-truth pairs. The text never says that selection used that metric or any paired data, so whether paired data chooses among initialisations is unclear (possible, not shown).
  - Hyperparameters: no validation split is described. Table 6 has a "– hyperparam. tuning" row that is not explained.
  - Baselines: the optimal-transport (OT) baseline "assumes that candidate targets are known". For OT, the authors "try both the entropic and non-entropic variants with multiple hyperparameter configurations and select the best figure" (Appendix B), which is selection against ground truth, for a baseline only. In Section 4.2 the OT solver is likewise chosen as "the solver with the lowest rank for each experiment".
  - Anchoring or seeding: not stated.
- Ground truth and scoring: ground truth is the true matching of each document's two embeddings. Scores are mean cosine similarity, top-1 accuracy and mean rank (random rank is n/2) (Section 4.2).

## Symmetries and errors
- Symmetries, isometries or automorphisms: not stated. The text summary says the paper does not discuss them.
- **Does it predict in advance which items will be confused?** No.
- Measures which items get confused, related to data properties? Not stated. The page does not enumerate mistranslated items. Failures are reported at the level of model pairs and seeds. Examples: "only 3 out of 15 runs achieving convergence" for e5 to gtr, versus "14 out of 15 seeds" for e5 to gte (Appendix E). gtr to e5 on TweetTopic has top-1 0.53 and rank 13.38 (Table 3). The authors "hypothesize" the qwen to gte shortfall "may be due to the substantial performance gap between the models" (Appendix C).
- Near-symmetries, graded confusion, symmetry breaking: not stated. Ablations (Table 6) remove loss terms, and top-1 falls to 0.00 for gte to gtr without VSP, cycle consistency or the latent GAN.

## Partial overlap
- Not stated as a controlled study. The only shared assumption is "their modality (text) and language (e.g., English)" (Section 2). The translators were "trained on NQ (drawn from Wikipedia), yet exhibit high cosine similarity" on tweets and medical records (Section 5). Attribute inference works on a term that "never appears in its training data" (Section 6). These are shifts in test domain. They do not vary which entities each side contains.

## Main results
- Section 5: "cosine similarity scores up to 0.92, top-1 accuracies up to 100%, and ranks as low as 1". The Introduction says "cosine similarity as high as 0.96", which differs; the abstract gives no number.
- Table 2, gte to gtr: vec2vec 0.75 cosine, 0.91 top-1, rank 2.64. The naive baseline gets 0.04, 0.00, 4084.15 and OT gets 0.70, 0.00, 3064.16. In same-backbone pairs, "the embeddings are close enough to be compatible" and baselines are comparable (Section 5).
- Cross-modal (Appendix D, Table 9): granite to CLIP, MS COCO R@16 0.23 against 0.75 for the CLIP baseline, "despite zero multimodal training". Section 5 says these translations are "not as strong as in Table 2".
- Section 6: zero-shot attribute inference, and inversion of "as many as 80% of emails and 67% of tweets" for some pairs. "These inversions are imperfect."
- Section 9: "The results in this paper are but a lower bound on inter-representation translation."

## Points that bear on the project
- Claim 2: it translates between separately trained models using disjoint, unpaired training sets. Both sides are text, from the same Wikipedia source. "disjoint sets of ... sequences sampled from NQ" (Section 4.1).
- Cross-modality is touched only in a preliminary form: "our vec2vecs can 'stitch' modalities onto unimodal models by translating to a multimodal model" (Appendix D). The target is CLIP, which was "trained in part on image data" (Section 5).
- Pairing is used at evaluation. For seed selection ("select the best of multiple initializations", Section 4.1) the criterion is not stated; Appendix E's convergence test ("80% top-1 accuracy") is ground-truth-based but is not said to be the selection rule.
- Instability: only 3 of 15 runs converged for one pair (Appendix E), so run-level variance is reported for convergence but not analysed by item.
- No ground-truth-controlled world, no registered predictions, no symmetry analysis, and no partial-overlap manipulation are stated.

## Could not determine
- The criterion for choosing the "best of multiple initializations", and whether it used paired data (not stated).
- Whether the NQ evaluation subset (65536) is disjoint from the 2-million training subset (not stated).
- Whether the "hyperparam. tuning" row in Table 6 used paired data.
- Whether any per-item error analysis exists in figures or tables not visible in the text.

## Verification
Checked against the raw arXiv HTML text (v4, 26 Jan 2026). About 27 distinct quoted passages: 24 verbatim, 3 minor wording fixes, 0 not found.
- Quote fixes: the ui/vi definition (now the exact sentence); "lower bound" (now complete: "... on inter-representation translation"); "Disjoint" lower-cased in the Section 4.1 quote.
- Section reference fixed: the "their modality (text) and language" quote is in Section 2, not Section 3.
- The 0.96 figure is in the Introduction, not the abstract (which has no number).
- Training-set sizes now settled: 1 million 64-token sequences per side, drawn from a 2-million NQ training subset (Section 4.1); Table 7 varies the amount.
- Paired data and seed selection: the text says only "we select the best of multiple initializations (see Appendix E)". No criterion is given, and Appendix E does not describe a selection rule. It measures convergence over 15 seeds as 80% top-1 accuracy, which needs ground-truth pairs, but this is not said to be the selection criterion. The earlier "apparently uses paired data" reading is therefore not supported; it is unclear. Training of the translator uses no paired data; evaluation, and selection of the OT baseline's solver (lowest rank), do use ground truth.
- Numbers checked and correct: Table 2 gte to gtr, Table 3 gtr to e5, Table 6 ablations, Table 8 and Table 9 values, 3/15 and 14/15 convergence.
