# Source 34: Balestriero & LeCun (2026), Platonic Representation Theorem for JEPAs

- **Read:** full text from the arXiv HTML (Sections 1-7, Appendix A proofs in part: A.4 scope and the proof of Theorem 4, Appendix B-C passages on pair-free alignment, video and limitations). Figures read through captions only. Appendix A.2 (proof of Theorem 1) and A.5 were not read line by line; the main-text statements were used.
- **Version:** arXiv 2610.39302v1 [cs.AI], 29 Oct 2026.

## What it does
It asks when separately trained modality encoders learn the same representation (the Platonic Representation Hypothesis). It proves that JEPAs (joint-embedding predictive architectures) trained separately on several modalities agree up to one rotation when their positive pairs are "good views" (two observations of one scene) drawn from a shared positive-pair distribution, and bounds the misalignment when the positives differ. It argues next-token prediction has the form of a "bad-view" JEPA, then tests this on image/text data (Flickr30k, COCO, web captions), with a scaling law, a captioner, and a pair-free alignment benchmark.

## Data and pairing
- Modalities: images (DINOv2, DINOv3, or an image JEPA) and text (BERT-style JEPA, next-token model, pretrained LMs); a little video (MSR-VTT).
- Trained on different modalities, separately: "No encoder ever sees the other modality." (Section 3, Setup). Text JEPAs are trained on caption groupings; image encoders mostly on crops.
- **Is any paired data used? Yes in most experiments; no in the pair-free test, with a caveat.**
  - Evaluation and the captioner fit "one orthogonal map on the validation pairs" (Section 3, Metrics).
  - The authors' own summary (Section 7): "Paired information thus enters through the definition of positives, one fitted linear map and, on Recap, captioner-generated texts, never through a cross-modal loss."
  - Good views for text "require knowing which texts describe the same scene, the grouping of human captions by image on Flickr and COCO" (Section 7). This grouping is within one modality, but it comes from image-caption annotation.
  - Pair-free test (Section 5.2): the Schnaus et al. method is run "unchanged", the map is "fitted on disjoint unpaired halves of COCO train2014 (images from one half, captions from the other)". The image encoder is pretrained DINOv2, and the text JEPA is trained on texts of 940M/100M web images grouped by image (Recap-DataComp texts partly written by an image captioner, per Section 7).
  - On the small Flickr pools the paper states that "With no pairs at all, matching these two small clouds ... stays at chance" for the Flickr-caption JEPA (Appendix C), and only web-text good-view JEPAs align well.
- Ground truth: the true image-caption pairs, scored by retrieval R@1/R@5, mutual 10-NN, FOSCTTM, and zero-shot classification.

## Symmetries and errors
- Ambiguity discussed: only the continuous rotation. Theorem 1 (Section 2.1): "Let M>=2 modalities share one positive-pair distribution, pi_1=...=pi_M=pi, and let the minimizers of L_pi be unique up to rotation. Then there is one embedding of the world h*: Z -> R^k such that every minimizer f_m* of L_m, for every modality m, satisfies f_m* o g_m = Q_m h* for some Q_m in O(k), so any two modalities agree up to the single rotation Q_m Q_m'^T."
- Proposition 2 (Section 2.2): "(i) every rotation of a whitened embedding is whitened, so no statistic of the first two moments of unpaired samples from two modalities identifies the rotation between them; (ii) ... k pairs ... [identify] the rotation". The text adds: "Higher-order structure of a finite world can reveal the rotation without any pair, as recent work shows [54]."
- Discrete symmetries, automorphisms, permutations of interchangeable entities: not stated. The words symmetry, automorphism and permutation do not appear in the text.
- Does it predict which items will be confused? No. Does it measure which items get confused? No (retrieval scores only).
- Near-symmetries, graded confusion, breaking a symmetry: not stated. Closest: a spectral eigengap result (below).

## Partial overlap
- Closest: Theorem 2 bounds misalignment when the two modalities' positives differ (kernel mismatch). Figure 2 uses a "second kernel of the same marginal that mixes in an unrelated kernel with weight 10^-4 to 1, as if a second modality had partly different positives."
- The theory assumes every observation determines its state: "The model still assumes that every observation determines its state, while a caption sees only part of a photograph; Section 2.2 covers that departure only through the kernel mismatch." Limitations (Section 7): "population statements over a finite world with injective renderings and matched marginals; real modalities are lossy".
- Modalities observing different sets of states (each side having things the other lacks): not stated. Marginals are required equal (both marginals of every pi_m equal p).

## Main results
- Theorem 1 (rotation identifiability, shared positives). Proposition 1: for l = squared distance with whitening, minimisers are "exactly Q Phi_pi, Q in O(k)" given a spectral gap mu_k > mu_{k+1}.
- Theorem 2 (3): the misalignment after the best rotation is at most (2 sqrt2 / delta) min(sqrt(k) ||K_pi1 - K_pi2||_2, ||K_pi1 - K_pi2||_F), delta the eigengap of K_pi2. Holds in 300 random finite worlds, error at most 18% of the bound.
- Theorem 3: nuisance costs alignment, error at least 2k(1 - min_m rho(f_m)).
- Proposition 3 and Theorem 4: good views induce the world's own kernel; bad views do not choose it, and agree "only insofar as their data make the positives connect the same states".
- Proposition 4: next-token loss "has the structure of a JEPA"; minimisers are "invariant under GL(k) ... so h is identified at best up to an invertible linear map, not a rotation". The text says "Section 2.3 assumes one encoder and a kernel on one space, so this is a prediction to test rather than a corollary."
- Experiments: good-view text JEPA beats next-token and masked-span in Table 1; 42 times fewer samples; a 109M text JEPA beats LMs up to 72B; pair-free Table 4 (e.g. FOSCTTM .018, 64.4% ImageNet-100 top-5); next-token "fails in half of its runs" (FOSCTTM .287).

## Points that bear on the project

**1. What is proven, and up to what.** The identified object is the embedding of the world's finite state set, up to a single continuous orthogonal map Q_m in O(k) per modality (Theorem 1). Nothing discrete (a permutation of entities) is identified or excluded. Assumptions, as stated: one finite world with p(z)>0; "injective rendering"; population optima; positives drawn from a symmetric pi_m with both marginals equal to p; "minimizers of L_pi be unique up to rotation" (given by Proposition 1 only for squared-distance loss, whitening, and eigengap); identity predictor ("JEPAs used as world models predict one embedding from the other through a learned predictor, often conditioned on an action, which our analysis does not cover"). Uniqueness is "proved for second-order anti-collapse, not for LeJEPA's full-distribution constraint".

**2. What the modalities must share.** Theorem 1 needs the same positive-pair distribution: "they must agree on which world states are positives" (Section 7). Each JEPA is trained on within-modality pairs (g_m(z), g_m(z')) with (z,z') ~ pi. In the good-view case these are "two observations of world states that the world itself relates, e.g., two photographs or two descriptions of one scene". So the sharing is of the latent world, its state probabilities p, and the relation pi between states. The theory has no cross-modal training pair, but the same scenes are observed in both modalities only at evaluation ("Over paired observations (x1,x2) of one world state", Theorem 3; Theorem 4(ii)) and in the Procrustes fit (Proposition 2(ii)). Training positives are two observations of one scene within one modality. In the experiments, which texts are views of one scene is taken from image-caption annotation (Section 7).

**3. Fit to the project's setting, as stated in the text.**
- Next-frame / next-token objectives: the theorems cover a JEPA with a symmetric positive-pair loss. Next-token prediction is treated as a "JEPA in disguise" (Proposition 4), but its identification is GL(k), "not a rotation", and the paper's claim that it aligns worse is labelled "a prediction to test rather than a corollary". Next-frame prediction is not discussed. Action-conditioned predictors are "not covered".
- Two independent episode streams, no shared episodes: the theory does not require shared episodes in training, only the shared world (p, pi). Whether a next-token stream's implied positives (prefix and continuation within one document) match across streams is, per the text, not guaranteed: "Bad-view JEPAs of two modalities therefore agree only insofar as their data make the positives connect the same states."
- Injective rendering with matched marginals: a caption-only description of part of a scene breaks injectivity; this is covered "only through the kernel mismatch" (Theorem 2). Whether the project's two streams satisfy matched marginals or injectivity is not addressed.
- Does the assumption set require each modality's model to be a JEPA trained on within-modality views of the same scenes? Yes for Theorem 1 as stated (a JEPA objective of form (1), positives from the shared pi, i.e. observations of related states). Next-token prediction is covered only heuristically.

**4. Discrete symmetries and partial overlap.** Not addressed (see sections above). The one graded result is Theorem 2's dependence on the eigengap delta: "directions separated from the rest of the spectrum by large gaps are protected, while directions near the end of the spectrum need not align at all". This concerns spectral directions, not entities.

## Could not determine
- Whether the experimental pair-free runs satisfy any theorem assumption exactly; the authors say "no experiment meets the hypotheses of Section 2.1 exactly".
- Any statement on repeated eigenvalues from entity symmetries: ties are mentioned only as "(any orthonormal top-k eigenvectors if K_pi1 has ties)" in Theorem 2, with no link to world symmetries.
- Appendix A.2 and A.5 proofs were not read in full.
