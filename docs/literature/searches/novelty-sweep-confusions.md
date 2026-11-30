# Novelty sweep: predicting which items get confused (searched 2026-11-30)

## How searched
About 14 web searches (standard and one extended mode) with varied queries: unpaired alignment plus symmetry, automorphism, ambiguity, swapped or confused items; Gromov-Wasserstein ambiguity; unpaired cross-modal alignment in controlled or synthetic worlds; language and vision models trained separately in simulated environments; emergent-language translation; Platonic-hypothesis tests with partial overlap; mirror and symmetric-part confusions. The arXiv query API returned nothing and Semantic Scholar returned HTTP 429, so citation trails were followed only through search snippets and by reading reference lists (Xu & Kanan 2026 and Syrota et al. 2026 were seen only as already-known sources). About 30 candidates were screened by title and abstract (search-result summaries and the first lines of the raw text); 6 were read in downloaded raw text (extracted with pypdf). Quotes below are verbatim from that extracted text; PDF line-breaks have been joined. Reading was by keyword search plus the relevant passages, not cover-to-cover, unless stated.

Overall finding of the sweep: no paper found that predicts, in advance, which items remain confused in unpaired alignment from the symmetries of a controlled world, or that grades confusion by near-symmetry. The nearest items describe confusion qualitatively or measure it afterwards.

## Candidates read

### Roads & Love, "Learning as the Unsupervised Alignment of Conceptual Systems", arXiv 1906.09012v3 (Jan 2020; not 2025-26 but the closest conceptual precursor). https://arxiv.org/abs/1906.09012
Read: abstract, introduction, results, discussion and methods (about 6,700 words, full text).
- Paired data: No for the alignment itself, which uses only within-system similarity structure; the true concept mapping is used only to score. Embeddings are built from existing text, image and audio datasets (GloVe on Common Crawl, Open Images, AudioSet), restricted to the concept intersection of two datasets, so the two systems cover the same concept set.
- Predicts which items are confused: Partly, in a general sense; not from symmetries. It argues from structure: "The more concepts there are, the greater the chance that concepts will be disambiguated from one another by virtue of each concept's similarity relations within the system." (Results) It reports "sensible mistakes": "alignment correlation favors sensible mistakes, where within-group misalignments (e.g., pear to apple) have a better score than across-group misalignments (e.g., pear to violin)." (Discussion) Also: "within-group misalignment reduces the alignment correlation by 0.16% and an across-group misalignment by 1.31%, which is roughly an eight-fold effect on alignment correlation for near versus far errors." (Results; the text reads "On average, a within-group mis-alignment reduces ...".) This is a property of the score, so about which wrong mappings the method would find hard to rule out, not a registered prediction of which items end up swapped.
- Controlled world / ground truth: Ground truth is the shared concept names across natural datasets; not a simulated world.
- Partial overlap: Not stated as a sweep. Only concept intersections are used; a noise-corruption test (noisy image embeddings) is reported.
- Closest point: "Difficult-to-align systems contain concepts that are equally similar to all other concepts. When all concepts are equally similar, there is no structure in the similarity relationships and no way to map concepts in one system to another system, since there is no way to resolve ambiguity." (Discussion)

### Li, Kementchedjhieva, Fierro, Søgaard, "Do Vision and Language Models Share Concepts? A Vector Space Alignment Study", arXiv 2302.06555 (TACL 2024). https://arxiv.org/abs/2302.06555
Read: abstract, method and the analysis sections on dispersion, polysemy and frequency (about 10,600 words extracted; keyword plus section reading).
- Paired data: Yes. "We induce the alignment from a small set of dictionary pairs, evaluating it on held-out data." (Section 3, Procrustes)
- Predicts which items are confused: No. It measures which concepts align better afterwards, by properties of the item: "concepts of lower dispersion are easier to align" (Image dispersion, Table 4); polysemy and frequency are analysed similarly.
- Controlled world / ground truth: Ground truth is a bimodal dictionary of image-text pairs built from ImageNet-style classes; no controlled world.
- Partial overlap: Not stated.
- Closest point: "LMs partially converge towards representations isomorphic to those of vision models, subject to dispersion, polysemy and frequency." (Abstract). An example of explaining per-item accuracy by item properties, with supervision.

### Dhimoïla et al., "A Unifying Framework for Concept-Based Representational Similarity", arXiv 2606.09653. https://arxiv.org/abs/2606.09653
Read: abstract, contributions, the synthetic data-generating-process descriptions (Section 4.1.2, Appendices H.1 and I) (about 20,000 words extracted; keyword plus passages).
- Paired data: Mixed. Purely unsupervised objectives are shown to fail on real embeddings: "on real embeddings, purely unsupervised objectives fail to recover meaningful instance-level alignment", and "as little as 1% paired data is sufficient to recover instance-level alignment when anchoring distributional objectives." (Abstract)
- Predicts which items are confused: Not stated. It observes that objectives disagree, not which items get confused.
- Controlled world / ground truth: Yes in the synthetic settings: "The second uses a separate linear generator with fully shared, partially shared, or entirely private factors. ... evaluates sharedness using ground-truth matching, permutation-calibrated dependence tests, and intervention controls." (Section 4.1.2) These are generated factors, not a simulated world with dynamics.
- Partial overlap: Yes, as shared versus private factors: "By varying the amount of shared structure, the experiment also tests whether alignment preserves private factors and whether equal factor marginals cause unsupported declarations of sharedness." (Appendix I)
- Closest point: the controlled shared/private factor sweep above (alignment methods here use some pairs).

### Gupta, Kansal, Jegelka, Isola, Garg, "Canonicalizing Multimodal Contrastive Representation Learning", arXiv 2602.17584. https://arxiv.org/abs/2602.17584
Read: abstract, introduction, theory and experiment summaries (about 31,000 words extracted; keyword plus passages).
- Paired data: Yes. The orthogonal map is fitted "for paired images x" and from "a small anchor set"; "fit using paired images". (Abstract; Section 6)
- Predicts which items are confused: No; the ambiguity discussed is a global orthogonal transform, not item swaps.
- Controlled world: No (CLIP, SigLIP, FLAVA on Oxford-Pets and similar).
- Partial overlap: Not stated.
- Closest point: "if the multimodal kernel agrees across models on a small anchor set ... then the two models must be related by a single orthogonal map Q" (Abstract), a identifiability-up-to-a-group result, with anchors.

### Dar, "mini-vec2vec", arXiv 2510.02348. https://arxiv.org/abs/2510.02348
Read: abstract, method and discussion (about 7,800 words; keyword plus failure-mode passage). Follows Jha et al. (known).
- Paired data: No for its own method (assignment found by a quadratic assignment step, "which finds a permutation that aligns the similarity matrices optimally"); the prior relative-representation method "requires a small set of paired anchors". (Section 2)
- Predicts which items are confused: No. Failure modes are reported as aggregate accuracy: "failure modes are not catastrophic ... leading to ~90% top-1 accuracy" (Discussion, as extracted; the line breaks before the full figure).
- Controlled world: No (text embedding models).
- Partial overlap: Not stated.
- Closest point: permutation-matching framing of unpaired alignment, scored against known correspondence of the same texts.

### Im, Liu, Hong, "Shape-of-You: Fused Gromov-Wasserstein Optimal Transport for Semantic Correspondence in-the-Wild", arXiv 2603.11618. https://arxiv.org/abs/2603.11618
Read: abstract, limitations and keyword passages (about 11,000 words extracted).
- Paired data: Not unpaired alignment between separately trained models; it matches keypoints between image pairs, with ground-truth keypoint pairs used for evaluation and supervised baselines compared.
- Predicts which items are confused: No, but names symmetry as a cause of errors: 2D appearance "fails to resolve geometric ambiguities arising from symmetries or repetitive features" (Abstract), and "Severe geometric ambiguities such as symmetric car parts at mid-range viewpoints can cause erroneous anchor matching" (Limitations).
- Controlled world: No (SPair-71k, AP-10k).
- Partial overlap: Not stated.
- Closest point: the abstract sentence above; an example of symmetry-driven mismatches in Gromov-Wasserstein matching, handled by adding a symmetry-breaking 3D structure, not predicted in advance.

## Screened out
- Koepke et al. 2026, arXiv 2604.18572 ("Back into Plato's Cave") — read in part; it questions whether mutual-kNN convergence evidence holds at scale ("captures only coarse structure"); no confusion prediction, no controlled world.
- McCann 2026, arXiv 2605.24577 (Polymorphism Is Rotation) — cross-seed residual-stream rotation fitted with Procrustes on activations; not unpaired alignment of items.
- Adly 2026, arXiv 2606.01090 — architectural symmetry priors and sample complexity on a controlled task; not alignment.
- Social-JEPA, arXiv 2603.02263 — arXiv page shows "Paper 2603.02263 withdrawn"; not used.
- Levy et al. 2025, arXiv 2502.07552 — already known (listed in brief).
- Nelson et al. 2026, arXiv 2603.11970 — identifiability in representation learning; abstract-level only, no unpaired cross-stream alignment seen.
- Generalized linear mode connectivity for Transformers, arXiv 2506.22712, and 2606.04754 (neuron identifiability) — weight-space symmetries of one architecture, not alignment of separately trained streams.
- Alvarez-Melis & Jaakkola 2018 (arXiv 1809.00013), Vedula et al. (2406.13507) — Gromov-Wasserstein alignment methods; abstract-level, no symmetry-based error prediction.
- Søgaard et al. 2018 and related cross-lingual isomorphism papers (1809.00150, 2004.04070, 2210.05098, 1908.07742) — non-isomorphism as a cause of failure; abstract-level only, no per-item prediction.
- SOTAlign (2602.23353) — semi-supervised, uses paired data.
- Gupta et al. "Better together" (unpaired multimodal) — seen only as a reference; not read.
- Milano & Nolfi 2026 (arXiv 2601.22948), GLIMO, Language-Guided World Models (2402.01695), RWML, WALL-E 2.0 — language grounded to a world by interaction or pretrained models, with paired experience.
- Luo et al. 2024 (CogSci) — unsupervised alignment of vision and word embeddings, pretrained models; not read beyond snippet.

## Not accessible
- Semantic Scholar citation API (HTTP 429) and the arXiv query API (empty responses): so no systematic list of papers citing Syrota et al. 2026 or Xu & Kanan 2026. A web search for citations of Syrota et al. found none; this is not evidence there are none.
- Pre-2023 and non-arXiv work (e.g. journal-only decipherment papers) was not searched here.
