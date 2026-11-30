# Source 26: Augmented Gromov-Wasserstein (AGW), breaking isometric ties

- **Read:** Full text of the PMLR PDF, including appendices (proofs A.1-A.4, semi-supervised results, experimental setup F), text-extracted locally. Figure content was only partly legible (text extraction); captions were read.
- **Version:** AISTATS 2024, PMLR 238. (Search results suggest an earlier arXiv version, 2307.10093, under another title; not read.)

## What it does
Gromov-Wasserstein (GW) matches points across two spaces using only within-space distances, so it cannot tell apart matchings related by an isometry. The paper proposes Augmented GW (AGW), a weighted sum of a GW term and a CO-Optimal-Transport (COOT) term. COOT compares raw feature values and learns a sample coupling and a feature coupling jointly. The aim is to break isometric ties and to allow priors on feature matches. It is solved by alternating optimisation and tested on single-cell multi-omic alignment and heterogeneous domain adaptation.

## Data and pairing
- Modalities or data sources aligned: simulated and real single-cell datasets (scGEM, SNARE-seq, CITE-seq, a mouse/lizard cross-species set), MNIST vs USPS digits, and Caltech-Office image embeddings (CaffeNet vs GoogleNet).
- Same data, different data, or different modalities? Different measurement types or feature spaces over related or identical cells; the digits are different datasets.
- **Is any paired data used?** Not by the method in the unsupervised setting, but ground truth is used for tuning. "However, we perform unsupervised alignment, and only use this information for benchmarking alignments and hyperparameter tuning." (Sec. 4.1.1). Domain adaptation tunes on a labelled validation set (F.3). Optional supervised variants anchor the match: "20% supervision means setting the alignment cost of 20% of the genes with their paralogous pairs to 0" (F.1); sample-level priors downscale costs for same-cell-type pairs; semi-supervised domain adaptation uses a few labelled target samples (Sec. 4.2, App. D).
- Ground truth and scoring: co-assayed data give true cell-cell matches, scored by FOSCTTM (fraction of samples closer than the true match; lower is better). CITE-seq gives antibody-to-gene feature truth (percentage of 25 antibodies whose top match is their gene). Digits: confusion matrices. Domain adaptation: classification accuracy.

## Symmetries and errors
- Does it discuss isometries or unresolved ambiguities? Yes. "GW distance remains unchanged under isometric transformations of the input data as it compares intradomain pairwise distances." (3.1.1). "it may become a curse when one has to choose the 'right' isometry among many that yield the same GW distance." (1.1). The example is a rotated 6 becoming a 9.
- **Does it predict, in advance, which items will be confused?** No. Confusions are explained after the fact, for example "6-2 misalignment by GW optimal transport is likely because one is a close reflection of the other across the y-axis" (3.3).
- Does it measure which items are confused? Partly: confusion matrices for digits (Fig. 1A), and "GW distance sometimes completely swaps the cell type clusters when they have a similar number of cells" (3.3). These are not related to a formal property of the data.
- Near-symmetries, graded confusion, breaking a symmetry? Related but not graded: "AGW's value will then depend on how 'far' a given isometry is from a permutation of rows and columns of the inputs" (3.2). Breaking a symmetry is done with feature-level supervision "that restricts reflections" (Fig. 1D). There is no quantitative relation between degree of violation and confusion rate.

## Which solutions tie, and what breaks the tie
- GW ties are all distance-preserving maps (isometries), an infinite family: "AGW covers much fewer isometries than GW distance... Similar to COOT, AGW only has at most finitely many, whereas GW has infinitely many isometries." (3.5)
- Theorem 1: for 0 < alpha < 1, if AGW(X,Y)=0, n >= d and X is full-rank with distinct singular values (Assumption 1), then "there exist a symmetric orthogonal matrix O and a permutation matrix P such that Y = XOP". Zero-cost solutions are therefore a permutation composed with a symmetric orthogonal map. Part 1: a column permutation of X gives AGW = 0.
- Does the tie-breaking feature term need paired or shared features? In the unsupervised form, no features are paired. The COOT term learns a feature coupling and compares raw values with a squared loss, L(x_ia, y_jb) = (x_ia - y_jb)^2 (Sec. 2.2). The proof requires X and Y to have the same shape, and the cross-species example has a shared feature subset used only in the supervised variant. Priors on feature matches are optional extras. Unlike Fused GW, it needs no auxiliary data: "AGW... can directly operate on the embeddings X and X' without any auxiliary information" (3.6).
- Strength of tie-breaking: not quantified. The paper gives only the qualitative statement above, the zero-cost characterisation in Theorem 1, and the relaxed triangle inequality (Prop. 1). It does not analyse how alpha controls the separation between tied solutions. The values of alpha are tuned (0.1-0.9; Table 2 lists values from 0.2 to 0.9).

## Partial overlap
Not stated for AGW itself. Unbalanced variants (UGW, UCOOT) are baselines, and "we leave extending AGW to unbalanced scenarios for future work" (Sec. 4). The cross-species set has "species-specific genes" (10,184 mouse, 1,563 lizard; F.1), but this is not studied as an overlap sweep.

## Main results
- Table 1: AGW has the lowest alignment error (FOSCTTM) in most datasets, for example scGEM 0.183 vs 0.198 (next best), CITE-seq 0.091 vs 0.116.
- Fig. 2: AGW assigns 19 of 25 antibodies to their encoding genes (UCOOT 16, COOT 15, bindSC 13).
- Table 2: AGW best in 6 of 9 unsupervised domain-adaptation pairs, for example AA 93.1 vs GW 86.2.
- AGW converges in about 1/5 of GW's iterations (Sec. 4.3).

## Points that bear on the project
- Isometry ties of GW are described as an infinite family: "GW has infinitely many isometries" (3.5). Tie-breaking is by an added feature-value term, not by world dynamics.
- Zero-cost solutions of AGW are characterised as permutation times symmetric orthogonal map (Thm 1), under full-rank and distinct-singular-value assumptions and equal shapes.
- The feature term is a raw-value comparison across feature sets (squared loss), usable with no paired features. Priors are optional: "This prior knowledge guides how the two metric spaces should be compared" (3.2).
- Hyperparameters and benchmarks use ground-truth matches: "only use this information for benchmarking alignments and hyperparameter tuning" (4.1.1).
- Confusions (reflection of digits, swapped cell-type clusters) are explained after the fact, with no registered predictions (3.3).

## Could not determine
- Figures 1-3 panels were not legible beyond captions and text.
- Whether the arXiv version differs from the PMLR version.
- Any quantitative bound on tie separation as a function of alpha: not stated.
