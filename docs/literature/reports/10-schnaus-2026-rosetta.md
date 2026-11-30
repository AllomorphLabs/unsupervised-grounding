# Source 10: Schnaus et al. (2026), GeoWarP, cross-modal alignment without paired data

- **Read:** arXiv HTML text, main paper and appendices A-E, read via a page-reading tool in two chunks (characters 0-200,000 of 202,848). The last ~2,800 characters were not read. The tool returned summaries with quotes, not raw text, so quotes below are as relayed.
- **Version:** arXiv:2610.09411v3, 3 Nov 2026.

## What it does
Asks whether independently trained embedding spaces from different modalities share enough geometry to be aligned with no pairs. The method, GeoWarP (Sec. 3, Algs. 1-2), takes two sets of unimodal embeddings. It runs k-means on each, matches cluster centres by maximising linear CKA (a quadratic assignment problem), and averages the matchings into a low-rank Gromov-Wasserstein-style plan. That plan gives pseudo-pairs through block-wise linear assignment, and an orthogonal map is initialised by Procrustes. It then alternates linear assignment on random batches with Procrustes updates (R=100). The claim: "paired examples are unnecessary for coarse cross-modal alignment."

## Data and pairing
- Modalities or data sources aligned: image and text (7 vision and 3 language models; MS COCO, SPC, DCI, DOCCI), text-text (NQ), single-cell RNA to ATAC (PBMC, SNARE-seq), fMRI (NSD), plus a broad survey across sciences (Sec. 4.1-4.3). Text-to-image generation in Sec. 4.5.
- Models: pretrained, independently trained unimodal models on different modalities. Pretrained weights are used throughout.
- **Is any paired data used:** Main setting: no. The setup draws disjoint halves so that "no sample is seen on both sides and no correspondence between the two sets exists" (App. B). The initialisation uses no pairs, only k-means clusters. Paired data is used in two places:
  - Optional few-pair extension (Sec. 4.4, App. A.1): pairs enter the quadratic assignment as a linear term and the Procrustes steps, weighted to "carry the same total weight as the unpaired samples in the batch." 0 to 1000 pairs.
  - Text-to-image (Sec. 4.5): "paired data enters the pipeline only through the cross-modal aligner" (0 to 100 pairs).
  - Evaluation uses paired validation data: "Retrieval is evaluated on the full paired validation set."
  - Hyperparameters: the same (C=30, S=30, b=10^4, R=100) for all experiments; classification sets are "used only for evaluation, with no validation-based model selection." Selection of those values is not stated. The relayed account says the App. A.2.2 sweeps report FOSCTTM, which would need paired data, but the paper does not say so.
- Ground truth: yes, the known caption-image (or cell-cell) pairs on held-out data. Scored by FOSCTTM (fraction of samples closer than the true match; lower is better), plus zero-shot classification and some retrieval. How FOSCTTM is computed in the cross-dataset COCO/SPC setting (no true pairing) is not stated.

## Symmetries and errors
- Symmetries or ambiguities: only general. "The Wasserstein Procrustes problem is jointly non-convex" and "Gromov-Wasserstein is NP-hard in general" (App. A.2.1). Pairing cluster centres "using the arbitrary order from k-means" leaves no explicit permutation, motivating the QAP solver. Centring and normalisation remove translation and scale. Isometry is assumed approximately ("Common initializations from word translation assume a high degree of isometry"), but cross-modal geometry is "mainly coarse." No analysis of automorphisms or symmetry groups.
- **Predicts in advance which items will be confused:** No. Not stated.
- Measures which items get confused: only a few examples (Fig. 19, App. C.4). SNARE-seq: "BJ and K562 are matched to each other." Nine lineages: "lymphoid and myeloid cells are mostly matched to each other, and muscle cells are drawn to the epithelial lineage." Redshift deciles: "Nothing is recovered." No causal account is given. Main text: "Not every image is mapped exactly to its corresponding caption, categories are correctly mapped."
- Coarse vs fine (App. E): "alignment across cluster centers is substantially stronger than alignment within individual clusters"; most alignment is in the first ten PCA dimensions; cosine similarities between 0.0 and 0.6 "carry most of the alignment."
- Near-symmetries, graded confusion, symmetry breaking: not stated. Success is related to a geometric score instead: CKA explains 69% of the variance in alignment performance (R^2=0.69, Spearman -0.82; Figs. 3c, 4e).

## Partial overlap
- Partly. The cross-dataset setting pairs MS COCO images with SPC captions, "so the two sides describe different scenes" (App. B); Sec. 4.1 reports FOSCTTM 0.236 versus 0.154 in-dataset, and App. C.1 says the two are comparable for some models. "Partially aligned pairs" share "some structure," but geometry "is not enough to identify individual samples" (App. C.4). Overlap is not varied as a controlled quantity.

## Main results
- Unpaired vision-language, average FOSCTTM 0.154 (GeoWarP) against 0.223 (mini-vec2vec); wins 17 of 21 pairs; vec2vec near random (Fig. 3a).
- Zero-shot, no classification data in alignment: CIFAR-10 top-1 47.4%, CIFAR-100 top-5 30.1%, ImageNet-100 top-5 26.5% (Fig. 3b).
- FOSCTTM: NQ 0.0000 (mini-vec2vec 0.0003); PBMC 0.0887 (SCOT+ 0.1215); NSD 0.0332 (Platonic Brain 0.0353) (Fig. 4d).
- Few pairs: with up to 20 pairs, 14x-28x lower FOSCTTM than the strongest baseline; 5.4x at 50 and 3.2x at 100 (Fig. 5).
- Seed variance: mini-vec2vec on gtr to gte, 0.0024 +/- 0.0045 (App. C.3). Without pairs "there is no signal to select the good run."

## Points that bear on the project
- Unpaired alignment of independently trained models on different modalities, scored against held-out ground-truth pairs: "paired examples are unnecessary for coarse cross-modal alignment" (abstract/Sec. 1). Models are pretrained, the data is natural, and there is no controlled world.
- The geometric start (cluster matching by CKA) uses no pairs (App. A.1, B). Hyperparameter selection is not described.
- Limitation stated: "Developing fully unsupervised alignment prediction scores remains an open problem" (Limitations); predicting success needs matched samples.
- Confusions are reported only as examples (Fig. 19, App. C.4), with no prediction or explanation. Neighbouring cell lineages and cell types are confused.
- The cross-dataset test uses sides that "describe different scenes" (App. B), with only a modest drop; this is not a graded overlap sweep.

## Could not determine
- How hyperparameters (C, S, b, R) were chosen, and whether paired data was involved.
- How FOSCTTM is computed for the cross-dataset setting.
- The final ~2,800 characters of the page (end of the appendices).
- Raw wording: quotes come via a summarising reader, and one passage in Sec. 4.4 was garbled.
