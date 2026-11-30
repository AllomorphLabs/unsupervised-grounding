# Source 28: vec2vec, unsupervised translation between text-embedding spaces

- **Read:** arXiv HTML full text including appendices, through a fetch tool that returns a model-generated summary of the page. It did not return the raw text. Quotes below are as reported by that tool and were not checked against the PDF. The HTML had garbled numbers ("11 million 6464-token", "22\-million"), so the training-set sizes are unclear.
- **Version:** arXiv 2505.12540v4, 26 Jan 2026. The page states no venue (the brief gives NeurIPS 2025).

## What it does
It asks whether text embeddings can be translated from one encoder's vector space to another's with no paired data. An attacker holds embeddings from an unknown encoder and can query a different one (Section 2). The method (Section 3) uses an input adapter per space, a shared backbone and an output adapter per space, all MLPs with residual connections. It is trained with adversarial losses at embedding and latent level, reconstruction, cycle consistency and "vector space preservation". The paper frames this as evidence for a "Strong Platonic Representation Hypothesis".

## Data and pairing
- Modalities or data sources aligned: text embedding models (gtr, e5, gte, stella, granite, qwen) and the multimodal clip (Table 1). Text-to-text is the main case. Text-to-CLIP is a preliminary case (Table 4, Appendix D, MS COCO).
- Same data, different data, or different modalities? The two translators' inputs come from "two sets of embeddings generated from disjoint sets of ... sequences sampled from NQ" (Section 4.1). Both sides therefore use text from the same source, Natural Questions (Wikipedia), but disjoint sets. The encoders differ in architecture and pretraining (Section 2), and their pretraining data is not detailed. Evaluation also uses TweetTopic, a MIMIC subset and Enron emails.
- **Is any paired data used?**
  - Training of the translator: no. Disjoint sets, no correspondences.
  - Evaluation only: yes. Metrics need ground-truth pairs, "ui = M1(di) and vi = M2(di)", embeddings "of the same input" (Section 4.2). MS COCO retrieval uses known caption-image pairs ("Each caption has a unique image", Appendix D).
  - Model or seed selection: "we select the best of multiple initializations (see Appendix E)" (Section 4.1). The criterion is not stated. Appendix E reports convergence as reaching "80% top-1 accuracy", which needs ground-truth matches.
  - Hyperparameters: no validation split is described. Table 6 has a "– hyperparam. tuning" row that is not explained.
  - Baselines: the optimal-transport (OT) baseline "assumes that candidate targets are known". For OT, the authors "try both the entropic and non-entropic variants with multiple hyperparameter configurations and select the best figure" (Appendix B), which is selection on test metrics.
  - Anchoring or seeding: not stated.
- Ground truth and scoring: ground truth is the true matching of each document's two embeddings. Scores are mean cosine similarity, top-1 accuracy and mean rank (random rank is n/2) (Section 4.2).

## Symmetries and errors
- Symmetries, isometries or automorphisms: not stated. The text summary says the paper does not discuss them.
- **Does it predict in advance which items will be confused?** No.
- Measures which items get confused, related to data properties? Not stated. The page does not enumerate mistranslated items. Failures are reported at the level of model pairs and seeds. Examples: "only 3 out of 15 runs achieving convergence" for e5 to gtr, versus "14 out of 15 seeds" for e5 to gte (Appendix E). gtr to e5 on TweetTopic has top-1 0.53 and rank 13.38 (Table 3). The authors "hypothesize" the qwen to gte shortfall "may be due to the substantial performance gap between the models" (Appendix C).
- Near-symmetries, graded confusion, symmetry breaking: not stated. Ablations (Table 6) remove loss terms, and top-1 falls to 0.00 for gte to gtr without VSP, cycle consistency or the latent GAN.

## Partial overlap
- Not stated as a controlled study. The only shared assumption is "their modality (text) and language (e.g., English)" (Section 3). The translators were "trained on NQ (drawn from Wikipedia), yet exhibit high cosine similarity" on tweets and medical records (Section 5). Attribute inference works on a term that "never appears in its training data" (Section 6). These are shifts in test domain. They do not vary which entities each side contains.

## Main results
- Section 5: "cosine similarity scores up to 0.92, top-1 accuracies up to 100%, and ranks as low as 1". The abstract says 0.96, which differs.
- Table 2, gte to gtr: vec2vec 0.75 cosine, 0.91 top-1, rank 2.64. The naive baseline gets 0.04, 0.00, 4084.15 and OT gets 0.70, 0.00, 3064.16. In same-backbone pairs, "the embeddings are close enough to be compatible" and baselines are comparable (Section 5).
- Cross-modal (Appendix D, Table 9): granite to CLIP, MS COCO R@16 0.23 against 0.75 for the CLIP baseline, "despite zero multimodal training". Section 5 says these translations are "not as strong as in Table 2".
- Section 6: zero-shot attribute inference, and inversion of "as many as 80% of emails and 67% of tweets" for some pairs. "These inversions are imperfect."
- Section 9: "The results in this paper are but a lower bound."

## Points that bear on the project
- Claim 2: it translates between separately trained models using disjoint, unpaired training sets. Both sides are text, from the same Wikipedia source. "Disjoint sets of ... sequences sampled from NQ" (Section 4.1).
- Cross-modality is touched only in a preliminary form: "our vec2vecs can 'stitch' modalities onto unimodal models by translating to a multimodal model" (Appendix D). The target is CLIP, which was "trained in part on image data" (Section 5).
- Pairing leaks in at evaluation and at seed selection ("select the best of multiple initializations"), with a ground-truth-based convergence test in Appendix E.
- Instability: only 3 of 15 runs converged for one pair (Appendix E), so run-level variance is reported for convergence but not analysed by item.
- No ground-truth-controlled world, no registered predictions, no symmetry analysis, and no partial-overlap manipulation are stated.

## Could not determine
- The exact training-set sizes (garbled in the HTML).
- The criterion for choosing the "best of multiple initializations", and whether it used paired data.
- Whether the "hyperparam. tuning" row in Table 6 used paired data.
- Whether any per-item error analysis exists in figures or tables not visible in the text.
- Whether the quotes match the PDF exactly (the tool returned summaries).
