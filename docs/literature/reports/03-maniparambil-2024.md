# Source 3: Maniparambil et al. (2024), vision and language encoders

- **Read:** arXiv HTML full text (arxiv.org/html/2401.05224), body, tables and appendices. All quotes were verified verbatim against the raw arXiv text (downloaded and converted to plain text), and the numbers against its tables; see "Verification" at the end.
- **Version:** arXiv v2, 22 Mar 2024 (CVPR 2024).

## What it does
It asks whether separately trained ("uni-modal") vision and language encoders learn similar latent spaces. It measures similarity with Centered Kernel Alignment (CKA, Eq. 1-2). It then proposes matching methods that need no training: a "seeded version of the fast QAP algorithm" (Sec. 4.1) and a "local CKA" score (Sec. 4.2, Eq. 6). The task is to recover the shuffled pairing of COCO images and captions. The encoders are pretrained (ViT, ConvNeXt, CLIP-V, DINOv2 on the vision side; sentence-transformers such as All-Roberta-large-v1 on the text side).

## Data and pairing
- Modalities or data sources aligned: images and captions (COCO 5k val, NoCaps val, XTD-10 cross-lingual, ImageNet-100 classification).
- Same data, different data or different modalities? Different modalities (vision against text), with pretrained encoders. Each encoder was trained by others, on data not described here. CLIP is included as a paired-trained comparison.
- **Is any paired data used:** Yes. The seeded QAP is run with "a base set ℬ = { ( 𝒛 i b , 𝒉 i b ) } i = 1 M of image-caption representations pairs" (Sec. 4.1; Sec. 4.2 says the base set consists "of aligned pairs of images and captions representations"), solving the objective "only partially on some unmatched query set", so the query set is unaligned. The seeds are ground-truth COCO/NoCaps pairs, chosen by clustering image embeddings and picking the sample closest to each cluster centre (Sec. 5.4). Base size M=320 and query size N=500 are fixed. Local CKA also uses the base pairs: a query pair is scored by CKA on the base set plus that pair (Eq. 6). The linear-regression and relative-representation baselines are fitted on the same aligned base pairs (Sec. 5.2). Stretching statistics use the query and base sets (Sec. 4.3). Appendix A: "we still get 70% matching accuracy when M/N=1."
- Ground truth: the original image-caption pairing. Scored by matching accuracy and top-5 retrieval (Sec. 5.3: "a query set is constructed by shuffling the captions"). Appendix H and I cover the reverse direction.

## Symmetries and errors
- Symmetries, isometries or ambiguities: not stated as an analysis. Sec. 2 only notes that CCA is invariant to invertible linear transforms and that CKA was introduced to mitigate this.
- **Does it predict, in advance, which items will be confused?** No. Not stated.
- Measures which items get confused: only anecdotally. Table A.12 shows five cases where the original image fell outside the top-5, and the retrieved images "closely resemble the corresponding caption." Sec. 5.4 and Appendix H (reverse setting, images shuffled) attribute the lower retrieval scores of the relative-representation method to "heightened semantic variability inherent in the image domain" and says "A considerable number of images share very similar captions." There is no systematic confusion matrix or link to a formal property of the data.
- Near-symmetries, graded confusion, breaking a symmetry: not stated. Table 1 does show CKA falling from 0.72 at 0% shuffling to 0.01 at 100%, which is a graded measure of how scrambled the pairing is, not of confusion between items.

## Partial overlap
- NoCaps is described as containing "novel concepts absent from COCO", so the cross-domain test (Table 2: COCO base samples, NoCaps queries) has some concept mismatch. This is a test-set property. The two encoders are not given different sets of things, and no overlap sweep is run. Otherwise not stated.

## Main results
- Table 2, COCO: CLIP cosine 97.1 matching / 96.1 top-5; local CKA with DINOv2 64.3 / 70.5; QAP with CLIP-V 72.3 matching; relative representations (DINOv2) 47.7 / 52.3.
- Table 2, NoCaps: local CKA (DINOv2) 58.7 / 61.8; QAP (CLIP-V) 67.3 matching.
- Table 3 (ImageNet-100, top-1/top-5): CLIP cosine 86.1/99.2; local CKA (ConvNeXt) 83.3/95.8; local CKA (DINOv2) 67.7/88.3.
- Table 4 (cross-lingual, "Avg." row, matching accuracy): CLIP 26.4, relative 36.3, linear 30.9, QAP 38.8. CLIP retrieval collapses on some non-Latin languages (ko 3.30, ru 4.10 at Retrieval@5).
- Table 6 ablation (matching accuracy): 10.1 with no CKA, 48.8 with CKA, 57.3 with stretching, 65.5 with clustering plus stretching.
- Table 5: QAP about 40 s; local CKA about 5 min.
- Abstract: "a possible matching of unaligned encoders exists without any training."

## Points that bear on the project
- Claim 2 (unpaired alignment): the "no training" matching uses known pairs as seeds. Sec. 4.2 describes a base set "consisting of aligned pairs of images and captions representations", with M=320 against N=500 queries (Sec. 5.4).
- Seed choice is a hyperparameter: seeds are picked by clustering and nearest-to-centre (Sec. 5.4), and Table 6 shows this adds accuracy (57.3 to 65.5).
- Claim 1 (controlled world with ground truth): the ground truth is the COCO caption pairing, in natural images and text, with no controlled generative world.
- Claim 3: no advance prediction of errors. The only error analysis is a small qualitative table of near-miss retrievals (Table A.12) and a remark that many images share similar captions.
- H4: the NoCaps "novel concepts absent from COCO" setting is the nearest thing to partial overlap, with 58.7 to 67.3 matching accuracy. It is not varied or swept.

## Could not determine
- The training data of each pretrained encoder, in the main text: Sec. 5.1 says only "across different training data regimes" and "a large text corpus"; Table A.13 lists vision training sets, not examined here.
- Whether a fully unseeded variant (M=0) is reported: not stated in what I read. The only M/N figure found is the M/N=1 remark in Appendix A.

## Verification

Checked against the raw arXiv HTML text. 18 quoted passages: 16 verbatim, 2 fixed, 0 not found.
- Fixed: the quote "a base set ℬ of aligned image-caption pairs" was a paraphrase. Sec. 4.1 actually reads "a base set ℬ = {...} of image-caption representations pairs"; the word "aligned" is in Sec. 4.2 ("consisting of aligned pairs of images and captions representations"). Replaced in "Data and pairing" and in the first bullet of "Points that bear on the project".
- Fixed: the attribution of the "heightened semantic variability" and "A considerable number of images share very similar captions" quotes to Appendix H alone; the passage is in Sec. 5.4 and Appendix H, about the relative-representation method's retrieval scores.
- Verbatim: "seeded version of the fast QAP algorithm", "we still get 70% matching accuracy when M/N=1", "a query set is constructed by shuffling the captions", "novel concepts absent from COCO", "closely resemble the corresponding caption", "a possible matching of unaligned encoders exists without any training", the Sec. 2 CCA/CKA remark, the Table A.12 and Table 1 text, and the others in the report.
- Numbers checked and correct: Tables 1, 2, 3, 4 (Avg. row; ko 3.30 and ru 4.10 are CLIP Retrieval@5), 5 and 6; M=320, N=500; v2, 22 Mar 2024.
- Small additions: Table 4's "Avg." row named; Table 2's COCO-base/NoCaps-query setup stated; the Read line and "Could not determine" updated.
- Conclusions unchanged: paired data is used (aligned base pairs seed QAP and local CKA, and fit the linear and relative baselines); the paper does not predict which items get confused; no near-symmetry or partial-overlap sweep.
