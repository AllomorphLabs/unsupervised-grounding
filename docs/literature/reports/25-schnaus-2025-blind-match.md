# Source 25: Blind vision-language matching as a quadratic assignment problem (Schnaus et al., CVPR 2025)

- **Read:** arXiv HTML version (arxiv.org/html/2503.24129), main text and appendices A-G, as raw text converted from the downloaded page. Quotes were verified verbatim against that raw text (no summarising reader). Figures were not viewed; figure values are not available.
- **Version:** arXiv 2503.24129 (version and date not stated in the HTML text); CVPR 2025.

## What it does
It asks whether vision and language embeddings can be matched with no paired data. Pairwise distances within each modality are compared, and matching classes is posed as a quadratic assignment problem (QAP) with a Gromov-Wasserstein-style distortion. The authors extend a Hahn-Grant dual-ascent solver (factorised, with auction and Jonker-Volgenant linear-assignment solvers and a primal heuristic). They test pretrained vision models (32 in Sec. 5 and App. E; the Introduction says 33) and language models (27) on class-level matching, and use the matching for unsupervised classification.

## Data and pairing
- Modalities or data sources aligned: class-name text embeddings against per-class image embeddings; CIFAR-10, CINIC-10, CIFAR-100, ImageNet-100 (Sec. 5, App. E); the text side averages embeddings over several prompts built from class names (Sec. 5, App. E). CocoCaptions is used for the shuffling analysis (Sec. 3).
- Same data or not: different modalities, separately pretrained models (DINO, DINOv2, DeiT, ConvNeXt, CLIP; SentenceTransformers and CLIP text). Not trained from scratch by the authors.
- **Is any paired data used:** the matching itself is described as unsupervised: "Given unpaired vision and language data points, {x_i} and {y_i}, we aim to find the permutation of rows and columns that minimizes their pairwise distortion" (Sec. 4.1). Paired or labelled information appears in these places:
  - Scoring uses ground-truth labels (accuracy against the true class-to-name permutation).
  - Sec. 3 and App. C use aligned ground-truth pairs and shuffle them (21 levels, 100 seeds in App. C; 100 random permutations per level in Sec. 3) to show that alignment degrades monotonically with shuffling. This motivates the objective; it is not part of the matching.
  - Class labels form the vision-side units: Eq. 1 averages image embeddings per class, and App. E says "After computing the image-wise embeddings, we normalize them and average them for every class, see Eq. 1."
  - Choosing the class subsets for Sec. 5.2 (Sec. 4.2): the alignment of a subset S is given as A(S) = sum over i,j in S of l(X_ij, Y_ij), with the same index i on both sides (Eq. 11). This scores each class against its own name, so it uses the true class-to-name correspondence. The paper does not comment on this. Sec. 4.2 states the aim as "we can find a subset of matching problems where a non-trivial match is very likely".
  - Choices made by looking at results: "In our preliminary analysis, we found the Gromov-Wasserstein distance to be superior to CKA for matching vision and language" (Sec. 5; App. B Table 3 reports accuracies). For ImageNet-100, "we observed an improved performance by encoding each class as \"<name>: <definition>\"" (App. E). Class names and prompts otherwise follow ASIF "whenever available". How these were judged is not stated, but accuracy against ground truth is the only measure reported.
  - No validation split or hyperparameter search is described; evaluation uses the test split (validation split for ImageNet-100). Solver settings are in App. D.2: stop when improvement is below epsilon = 1e-6; the auction epsilon starts at 0.1 and is multiplied by 0.9 each iteration. How they were chosen is not stated.
  - Solver initialisation: "we initialize the problem with the FAQ [49] and 2opt [8] heuristics, using the best result from 100 random seeds" (Sec. 4.1). This is not paired data.
  - Unsupervised classifier (Sec. 5.4): K-Means on image embeddings, with clusters matched to language embeddings "relying only on the pairwise distances"; ground-truth labels are used only for scoring (App. F.2).
- Ground truth: yes, the class identity. Scored as matching accuracy against the true class-to-name permutation (chance 10% for N=10); also unsupervised-classification accuracy.

## Symmetries and errors
- Symmetries or ambiguities: Sec. 6: "Another issue is symmetry: vision-language matching may be ambiguous due to multiple (equivalent) local minima." No further discussion of symmetry is given. App. C explains why randomly initialised networks show the same shuffling trend; the Fig. 9 caption says "Random networks roughly preserve distances: Observe that the mode of the empirical Lipschitz constant is close to 1, which suggests that network encoding approximately preserves the distances in the input domain." This concerns the shuffling analysis, not which classes are confused.
- **Predicts in advance which items will be confused:** no (not stated).
- Measures which items get confused: no per-class confusion is reported. Sec. 5.2: "some categories adversely affect the matching, suggesting their different representation in vision and language models." Sec. 6: "some concepts are abstract and appear only in one of the modalities, e.g. “freedom of speech”" and "For such concepts, conforming vision-language embedding spaces without explicit supervision are highly unlikely." Sec. 5.2: "On CIFAR-100, the performance of DINOv2 declines more sharply than for the other models. Thus, some classes degrade the matching, if added." The classes responsible are not named in the text.
- Near-symmetries, graded confusion, breaking a symmetry: not stated.

## Partial overlap
- Not tested. Sec. 6 notes that "some concepts are abstract and appear only in one of the modalities". Sec. 4.2 picks class subsets where "a non-trivial match is very likely"; both sides always contain the same N classes.

## Main results
- Table 1 (CIFAR-10, DINOv2): the proposed solver and Gurobi both reach 100% accuracy and the global optimum. MPOpt 94%, FAQ 38%, OT 33.5%, LocalCKA 18.5%, random 6.5%.
- Sec. 5.1 (N=10): DINOv2 about 80% on CIFAR-10 and 100% on CINIC-10. "it is the pre-training strategy that seems to have a larger impact than the model size."
- App. F, Table 7 (Gromov-Wasserstein distortion, all-mpnet text model): CIFAR-10 CLIP 20.5%, DeiT 28.5%, DINOv2 69.5%; CINIC-10 CLIP 50.0%, DeiT 10.0%, DINOv2 79.0%. Our solver and Gurobi find the global optimum for all problems in Table 7 (Global? 100% in every row), so these failures are not search failures. The paper notes: "For all but four experiments (all-mpnet-base-v2 on CIFAR-10 for all three vision models and on CINIC-10 with DeiT), the global optimum also leads to the best matching accuracy".
- Sec. 5.2 (N>10): accuracy drops as N grows; CLIP is best on most sizes.
- Table 2 / Table 6 (unsupervised CIFAR-10): DeiT with All-Roberta 45.4% classification, 50.5% matching, against 84.6% / 100 for ground truth. DINOv2 reaches 51.1%.
- App. B, Table 3 (DINOv2, all-mpnet): Mutual k-NN, CKA and Gromov-Wasserstein all fit one decomposable form. Accuracy on CIFAR-10 / CINIC-10: 59.0 / 70.0, 63.5 / 80.0, 69.5 / 79.0%.

## Points that bear on the project
- Claim 2 (unpaired alignment of separately trained models): this is matching of separately pretrained vision and text models with no pairs. Pretrained weights are used. Alignment is of class-level units (N up to 100), not of a world's states or events.
- Claim 1: no controlled world; ground truth is class identity on natural-image datasets.
- Claim 3: no advance prediction of confusions. Failures are attributed to model differences: "different representation in vision and language models."
- H3: the global optimum is reached yet accuracy stays low in some rows (Table 7, CINIC-10 DeiT with all-mpnet: accuracy 10.0%, Global? 100%), so the objective's optimum can differ from the true matching. The paper does not relate this to symmetry. It mentions only "multiple (equivalent) local minima."
- H4: no partial-overlap test.

## Could not determine
- How the Gromov-Wasserstein-over-CKA choice, the ImageNet-100 prompt format and the solver settings were judged (not stated; reported accuracies are against ground truth).
- The figure contents (not viewed). Whether figures list specific confused classes: none are named in the text.
- Exact arXiv version and date.

## Verification
Checked against the raw arXiv HTML text. Of 12 quoted passages in the original report, 5 were verbatim (the Sec. 6 symmetry sentence, "freedom of speech", "seems to have a larger impact than the model size", the "different representation in vision and language models" fragment, "multiple (equivalent) local minima"), 4 had wording differences and were fixed (the App. E per-class averaging sentence; the FAQ and 2-opt seeding sentence; the Sec. 4.2 "likely to succeed" phrase, which is "a non-trivial match is very likely"; the Sec. 5.2 "some classes adversely affect" sentence, which says "categories"), and 3 were not found (the "no validation split or hyperparameter tuning" phrase, the "near-isometric random networks, where the empirical Lipschitz constant peaks near 1" phrase, and "global optimum 100%"); these were replaced with the real passages or reworded.
Other changes:
- The 1.5-hour Gurobi limit belongs to the larger-scale solver comparison (Fig. 6, App. E), not to the Sec. 4.2 subset selection; the matching runs use a one-hour limit. Removed the wrong attribution.
- Added that Eq. 11 scores subsets with the same index on both sides, so subset selection for Sec. 5.2 uses the true class-to-name correspondence. The report previously said this was not stated; the paper gives the equation but does not comment on it.
- Added the choices made on accuracy (GW over CKA, ImageNet-100 definition prompts) and the test-split use; corrected the claim that App. C attributes results to near-isometry (it says random networks roughly preserve input distances).
- Noted the Introduction says 33 vision models against 32 in Sec. 5 and App. E; added the Sec. 6 and App. F.3 passages (abstract concepts in one modality; four rows where the global optimum is not the most accurate).
- Numbers checked and unchanged: Tables 1, 2, 3, 6 and 7 values, Sec. 5.1 (80% / 100%), 21 shuffling levels and 100 seeds, epsilon settings.
Conclusions unchanged: the matching uses no paired data, but class labels define the units, ground truth is used for scoring, and (newly noted) for choosing subsets in Sec. 5.2. The paper does not predict or analyse which classes get confused beyond the generic statements above.
