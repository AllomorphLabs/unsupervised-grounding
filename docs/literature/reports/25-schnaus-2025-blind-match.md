# Source 25: Blind vision-language matching as a quadratic assignment problem (Schnaus et al., CVPR 2025)

- **Read:** arXiv HTML version, main text and appendices A-G, but through a page-reading tool that returns a summary of the page, not the raw text. The tool read the page in two parts (characters 0-100,000 and 100,000-152,160), so all of it was covered. Quotes below are as the tool returned them and were not checked against the PDF. Figures were not viewed; figure values are not available. Per-appendix detail for C is thinner than for D-F.
- **Version:** arXiv 2503.24129 (version and date not stated in what was read); CVPR 2025.

## What it does
It asks whether vision and language embeddings can be matched with no paired data. Pairwise distances within each modality are compared, and matching classes is posed as a quadratic assignment problem (QAP) with a Gromov-Wasserstein-style distortion. The authors extend a Hahn-Grant dual-ascent solver (factorised, with auction and Jonker-Volgenant linear-assignment solvers and a primal heuristic). They test pretrained vision models (32) and language models (27) on class-level matching, and use the matching for unsupervised classification.

## Data and pairing
- Modalities or data sources aligned: class-name text embeddings against per-class image embeddings; CIFAR-10, CINIC-10, CIFAR-100, ImageNet-100 (Sec. 5, App. E). CocoCaptions is used for the shuffling analysis (Sec. 3).
- Same data or not: different modalities, separately pretrained models (DINO, DINOv2, DeiT, ConvNeXt, CLIP; SentenceTransformers and CLIP text). Not trained from scratch by the authors.
- **Is any paired data used:** the matching itself is described as unsupervised. Paired or labelled data appears in these places:
  - Scoring uses ground-truth labels.
  - Sec. 3 and App. C use aligned ground-truth pairs and shuffle them (21 levels, 100 seeds) to show that alignment degrades monotonically with shuffling.
  - App. E: "image embeddings are normalized and averaged per class", so class labels are used to form the vision-side units. The tool reported this as a description, not a quote.
  - Hyperparameter choice: the tool reported "no validation split or hyperparameter tuning" described. The paper states solver settings (stopping epsilon 1e-6; auction epsilon starting at 0.1, times 0.9 per iteration; App. D.2). How they were chosen is not stated.
  - Seeding: the primal heuristic is "seeded by FAQ and 2-opt over 100 random seeds" (Sec. 4.1). This is solver initialisation, not paired data.
  - Sec. 4.2 selects class subsets using the distortion matrices (p-dispersion, Gurobi, 1.5-hour limit). Whether ground-truth results guide the selection is not stated.
- Ground truth: yes, the class identity. Scored as matching accuracy against the true class-to-name permutation (chance 10% for N=10); also unsupervised-classification accuracy.

## Symmetries and errors
- Symmetries or ambiguities: Sec. 6 "vision-language matching may be ambiguous due to multiple (equivalent) local minima." App. C attributes shuffling results for random networks to near-isometry: "near-isometric random networks, where the empirical Lipschitz constant peaks near 1" (paraphrase by the tool; Fig. 9).
- **Predicts in advance which items will be confused:** no (not stated).
- Measures which items get confused: no per-class confusion is reported. Sec. 5: "some classes adversely affect the matching, suggesting their different representation in vision and language models." Abstract concepts, for example "freedom of speech", are said to be unlikely to match without explicit supervision. On CIFAR-100, DINOv2 drops faster than other models as classes are added.
- Near-symmetries, graded confusion, breaking a symmetry: not stated.

## Partial overlap
- Not stated. Closest: Sec. 4.2 picks class subsets "where matching is likely to succeed"; both sides always contain the same N classes.

## Main results
- Table 1 (CIFAR-10, DINOv2): the proposed solver and Gurobi both reach 100% accuracy and the global optimum. MPOpt 94%, FAQ 38%, OT 33.5%, LocalCKA 18.5%, random 6.5%.
- Sec. 5.1 (N=10): DINOv2 about 80% on CIFAR-10 and 100% on CINIC-10. Pre-training "seems to have a larger impact than the model size."
- App. F, Table 7 (Gromov-Wasserstein distortion, all-mpnet text model): CIFAR-10 CLIP 20.5%, DeiT 28.5%, DINOv2 69.5%; CINIC-10 CLIP 50.0%, DeiT 10.0%, DINOv2 79.0%. Solutions are global optima in every listed row, so the failures are not search failures.
- Sec. 5.2 (N>10): accuracy drops as N grows; CLIP is best on most sizes.
- Table 2 / Table 6 (unsupervised CIFAR-10): DeiT with All-Roberta 45.4% classification, 50.5% matching, against 84.6% / 100 for ground truth. DINOv2 reaches 51.1%.
- App. B: Mutual k-NN, CKA and Gromov-Wasserstein all fit one decomposable form. On CIFAR-10 and CINIC-10: 59.0 / 70.0, 63.5 / 80.0, 69.5 / 79.0%.

## Points that bear on the project
- Claim 2 (unpaired alignment of separately trained models): this is matching of separately pretrained vision and text models with no pairs. Pretrained weights are used. Alignment is of class-level units (N up to 100), not of a world's states or events.
- Claim 1: no controlled world; ground truth is class identity on natural-image datasets.
- Claim 3: no advance prediction of confusions. Failures are attributed to model differences: "different representation in vision and language models."
- H3: the global optimum is reached yet accuracy stays low in some rows (CINIC-10 DeiT with all-mpnet, 10.0%, "global optimum 100%"), so the objective's optimum can differ from the true matching. The paper does not relate this to symmetry. It mentions only "multiple (equivalent) local minima."
- H4: no partial-overlap test.

## Could not determine
- Whether any hyperparameter, prompt or subset choice used paired or labelled evaluation (not stated in what was returned).
- Raw wording of App. C and the figure contents (read only through a summarising tool).
- Whether the paper lists specific confused classes in figures or per-class tables (none seen in the text returned).
- Exact arXiv version and date.
