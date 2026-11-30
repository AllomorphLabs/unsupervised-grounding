# Source 9: Gromov-Wasserstein alignment of word embedding spaces

- **Read:** Full text of the PDF (pp. 1881-1890, EMNLP 2018): all sections, Algorithm 1, Figures 1-4, Tables 1-2. There are no appendices. The tables came out of the PDF text extractor garbled, so only cells I could place with confidence are quoted below.
- **Version:** EMNLP 2018 proceedings, pages 1881-1890 (https://aclanthology.org/D18-1214.pdf)

## What it does
The paper asks how to match words across two languages using only monolingual embeddings, with no parallel data. Each language's embeddings give a within-language matrix of word-to-word cosine similarities. The method finds a soft coupling between the two vocabularies that minimises the Gromov-Wasserstein (GW) discrepancy between those two matrices. It uses an entropy-regularised optimiser (Sinkhorn iterations; Algorithm 1). For large vocabularies, GW is solved on a subset and an orthogonal (Procrustes) map is then fitted to the coupling and applied to the rest. Evaluation is on translation accuracy (P@1) against bilingual dictionaries.

## Data and pairing
- Modalities or data sources aligned: word embeddings of two languages (fastText on Wikipedia, from Conneau et al. 2018; and the Dinu et al. 2014 embeddings and dictionaries).
- Are the models trained on the same data, on different data from the same source, or on different modalities? Different monolingual corpora of the same kind (text only). Embeddings are taken as given, not trained by the authors. Section 4.3 notes the fastText corpora are "very large and highly comparable--across languages-- corpora (Wikipedia)".
- **Is any paired data used:** No, for the method. Section 3.2: "We emphasize that at no point we use train (let alone test) supervision available with many datasets--model selection is done solely in terms of the unsupervised objective." Hyperparameter choice is a fixed rule: "we first try the same fixed value (lambda = 5e-5), and if the regularization proves too small (by leading to floating point errors), we instead use lambda = 1e-4". Dictionaries are used only for scoring. A supervised Procrustes baseline with 5K words is the comparison, not part of the method. Uniform word weights are used to avoid "providing our method with additional information not available to others" (Section 3.1).
- Is there a known ground truth for the alignment, and how is it scored? Yes, the bilingual dictionaries, scored by P@1 (Tables 1-2).

## Symmetries and errors
- Does it discuss symmetries, isometries, automorphisms, or ambiguities that alignment can't resolve? Only the rotational freedom of embeddings, not symmetries of the word relations. Section 2.2: "the mono-lingual embeddings are estimated in a relative manner, leaving, e.g., an overall rotation unspecified." Section 3.1 says GW "operates on distances between pairs of points". Footnote 1 says the discrete formulation "is essentially an instance of the well-known (and NP-hard) quadratic assignment problem". Section 3.1 says the GW objective is "non-linear... but non-convex too". Section 4.2 notes the entropy limit: "In the limit lambda -> 0, when n = m, the solution converges to a permutation matrix" (footnote 5).
- **Does it predict, in advance, which items will be confused?** No.
- Does it measure which items get confused, and relate that to any property of the data? Not stated. There is no error analysis by word. The only relation reported is between language pair and speed or accuracy: "computing GW distances between closer languages (such as EN and FR) leads to faster convergence than for more distant ones (such as EN and RU)" (Section 4.2).
- Anything resembling near-symmetries, graded confusion, or breaking a symmetry? Not stated.

## Partial overlap
- Not stated as a study. The setup assumes equal vocabulary sizes: "For simplicity, we let m = n and d_x = d_y" (Section 2). Scaling uses the first K=20,000 words of each frequency-ordered list (Section 4.2). Nothing is said about the two sides containing different sets of things.

## Main results
- Table 1 (Conneau et al. dataset, fastText on Wikipedia): GW is reported as comparable to the adversarial method of Conneau et al. on EN-ES, EN-FR, EN-DE and EN-IT. EN-RU is clearly lower for GW (extracted cells include 26.1 and 35.4 for lambda=1e-4, against 52.4 and 61.4 for the adversarial method in the extraction; I could not confirm the column alignment). GW runs in about 70 or 37 minutes against 957 for Conneau et al.
- Table 2 (Dinu et al. dataset): with normalisation, GW gets 49.21 (EN-IT), 46.5 (EN-DE), 18.3 (EN-FI) and 37.60 (EN-ES), as best I can read the extracted cells. The text says the unnormalised version gives "poor results" there.
- Figure 2: "the objective (red dashed line) closely follows the metric of interest (translation accuracy, not available during training)".

## Points that bear on the project
- Failure condition, uneven distances: Section 4.3: "Part of what makes this dataset hard is the wide discrepancy between word distance across languages, which translates into uneven distance matrices (Figure 3), and in turn leads to poor results for G-W." Normalising the similarity matrices to the same range fixed most of it. The text also says a careful choice of lambda "can obviate the need for this step".
- Failure condition, non-comparable corpora and distant languages: Section 4.3 says the easy benchmark's "strikingly high performance of all methods on this task belies the hardness of the general problem", because the corpora are highly comparable and the languages closely related. Section 4.2 reports slower learning for EN-RU. The Dinu dataset is described as "substantially harder".
- Regularisation: with small lambda the problem is "a harder (more non-convex) optimization problem"; larger lambda gives smoother improvement "at a price of some drop in performance" (Section 4.2). The runs used a very small lambda (5e-5 or 1e-4) after normalising the matrices.
- No supervision is used to tune. The unsupervised objective is the selection criterion, and the paper states it tracks accuracy (Section 4.2: "its value closely follows the true metric of interest").
- Scope: both sides are the same kind of data, text embeddings of the same size and similar content, in the same format. The paper does not test any pairing of different modalities or different worlds.

## Could not determine
- Exact Table 1 and Table 2 cell values (extraction garbled the layout, so several columns are ambiguous).
- Whether any failure beyond those named above (for example, behaviour at chance level) occurs. The paper does not report one for this method.
