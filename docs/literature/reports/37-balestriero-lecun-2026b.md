# Source 37: Balestriero & LeCun (2026b), Platonic Reasoning

- **Read:** full text from the PDF shared by Shane on 1 December 2026 (Sections 1-5; Appendices A-L,
  including the proofs of Theorems 1-3 and Propositions 1-3, the domain details, the limitations and
  every results table). Figures read through their captions.
- **Version:** "Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data",
  arXiv 2611.41696v1 [cs.AI], 30 Nov 2026. The sequel to source 34 (cited there as [8]).

## What it does
Given a frozen encoder of one modality (the "anchor", e.g. DINOv2 for images, a self-supervised
encoder for EEG or physics simulations), it trains a text JEPA whose positive views are chosen by
how well the resulting encoder aligns with the anchor ("Platonic View Search"), then maps the anchor
into the text JEPA's space with one linear map fitted on a few pairs, and reads the modality through
a language model. Theory: the anchor caps how well any text encoder can align with it (Theorem 1);
views reaching the cap exist for every anchor (Theorem 2); the search's reward is maximal exactly at
them (Theorem 3).

## Data and pairing
- **Is any paired data used? Yes, always.** "Only the map is fitted on pairs" (Section 4.1), with
  "10 pairs that fit one linear map from the anchor to the Platonic JEPA" in the reasoning results
  (Section 1), and "A few hundred held-out pairs also choose the views and settings, but no network
  trains on them" (Section 1).
- **Zero pairs fails in their domains** (Appendix H, Limitations): "A few pairs are needed. Without
  any pair, distribution matching alone barely aligns the unlabeled samples of the two modalities.
  Retrieval R@1 reaches .012 to .017 on COCO photographs and at most .003 in every other domain
  (data/zeropair.csv). Every map we report is thus fitted on at least ten pairs."
- The zero- and few-pair alignment they use is that of Schnaus et al. (2026), their reference [90]:
  "With few pairs, the map can also be fitted on the unpaired samples of both modalities, anchored
  on the pairs, which gives the anchored alignment [90]" (Section 3.1); "We use the pair-anchored
  Wasserstein Procrustes of Schnaus et al. [90]" (Appendix E.1).

## Symmetries and errors
- The ambiguity treated is continuous (a rotation, or one linear map). Theorem 1: "Every whitened
  encoder f of the target modality, however it is trained and on however many pairs, satisfies
  max_Q E<f(x1), Qg(x2)> <= k rho", i.e. a ceiling on linear alignment, not a prediction of errors.
- The nearest thing to residual ambiguity (Appendix E.2): "With fewer pairs than dimensions, the
  pairs determine the rotation only on their span. The singular value decomposition completes the
  rotation arbitrarily outside this span."
- **Discrete symmetries, automorphisms, interchangeable entities: not stated.** Which items get
  confused is reported by example (Figures 10 and 15) but not predicted; near-symmetries and graded
  confusion: not stated.

## Partial overlap
- Theorem 1(ii), in their world model, splits the misalignment into the two encoders' nuisance
  energies and the mismatch of their world parts: "E||f(x1) - Qg(x2)||^2 = N(f) + N(Qg) +
  E||a_f(z) - Qa_g(z)||^2".
- "When the target modality only sees part of the world, e.g., when a caption describes part of a
  photograph, (ii) no longer applies, and the ceiling drops through b." (Section 2.1; b is the part
  of the anchor the target modality can predict.)
- "PVS certifies the world that the modalities share. ... What the anchor cannot see, e.g., the
  sentiment of a review against an image anchor, is treated as nuisance." (Appendix H, Assumptions.)

## Next-token models
- On the same 10M Wikipedia sentences, next-token prediction aligns with DINOv2-g far below the
  Platonic JEPA in WIT-1024 mutual 10-NN (.123, read at its token mean, against .188; Table 16). This concerns representation
  geometry, which the project's method does not use.

## Relevance to the project
- **H2:** they report that zero-pair alignment by distribution matching essentially fails on real
  modalities. The project aligns with zero pairs, by a structured search in small simulated worlds,
  which is the regime they leave open.
- **H3:** untouched. Few pairs settle discrete assignments (which agent is which), and the paper
  predicts no confusions; its residual ambiguity is the continuous completion of a rotation.
- **H4:** Theorem 1(ii) and the "ceiling drops through b" remark are the representation-level
  counterpart of scoring overlap on shared facts.
- **Novelty:** unchanged. Theorem 1 holds for any encoder but bounds linear alignment with pairs; it
  does not predict which items are confused, under discrete symmetries, with no pairs.
- **A possible exploratory baseline:** Schnaus et al. (2026) [90], run with no pairs, as a
  representation-geometry competitor to the project's method.
