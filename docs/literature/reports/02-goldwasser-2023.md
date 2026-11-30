# Source 2: Goldwasser et al. (2023), a theory of unsupervised translation

- **Read:** Full arXiv HTML text, downloaded raw and converted to text locally (no summarising reader). Read in full: abstract-level introduction and 1.1, sections 2, 3.1, 3.2 and 4. From the appendices only the definition of plausible ambiguities (A.1), one line of the proof sketch for Theorem 3.5, and the related-work passage on source/target asymmetry. Appendices B-E, G-J not read beyond that.
- **Version:** arXiv 2211.11081v2 [cs.CL], 3 Nov 2023 (NeurIPS 2023).

## What it does
It asks when text in a source language (the motivating case is whale communication) can be translated into a target language with no parallel data, given only source text and a prior over plausible target texts. A translator is a one-to-one map f_theta; the estimator is maximum likelihood (MLE): choose the translator that makes the translated source texts most probable under the prior. Two randomised toy languages are analysed: a random knowledge graph (each text is an edge between two nodes) and a "common nonsense" model (texts are uniform over sets sharing a randomly removed part). The bounds are information-theoretic, on error against a hypothetical ground-truth translator.

## Data and pairing
- Modalities or data sources aligned: text to text (source language to target language, via a prior over target text). No images, video or world model.
- Are the models trained on the same data, different data from the same source, or different modalities? The prior is "an LM approximately nu learned from many examples in the target domain" (1.1); the source is a sample of m unlabelled source texts. Different corpora; theory only, with small synthetic experiments.
- **Is any paired data used?** No. "UMT (with a prior) [is] finding an accurate theta given m iid unlabeled source texts x1,...,xm ~ mu and oracle access to prior rho" (1.1). Supervised translation appears only as a comparison.
- Ground truth and scoring: a "hypothetical ground-truth translator f_star" is assumed to lie in the translator family (realizability). Error is "err(theta) := Pr_{x~mu}[f_theta(x) != f_star(x)]" (1.1, Section 2).

## Symmetries and errors
- Symmetries or unresolvable ambiguities: no symmetry or automorphism treatment in sections 2-4. Ambiguity appears in the discussion of Theorem 1.2: "Even with m=infinity source data, there could still be errors in the mapping. For instance, there could be multiple triangles in the source and target graphs that lead to ambiguities. However, for complex knowledge relations (degree d >> 1/alpha^2), there will be few such ambiguities." For Theorem 3.5 the proof "creates a model with O(log n) independent 'ambiguities' that cannot be resolved" (3.2). Appendix A.1 defines gamma-plausible ambiguities: "for example, left<->right would constitute a gamma-plausible ambiguity if one could swap the two words".
- **Predicts in advance which items will be confused?** No. Bounds are on the fraction of wrong translations, not on which ones.
- Measures which items get confused? Experiments report error or accuracy against samples and parameters (Figures 4-5), not which items are confused or why. Not stated otherwise.
- Near-symmetries, graded confusion, breaking a symmetry: not stated in sections 2-4. The nearest idea is that the plausible-ambiguity set is defined by a threshold gamma on how often a relabelling yields zero-probability text (A.1).

## Partial overlap
- In the knowledge-graph model the source is a subset of the target: "The target graph is assumed to contain n nodes, while the source graph has r <= n nodes corresponding to an (unknown) subset of the n target nodes" (1.1). Agreement alpha is on edges inside that subgraph: "alpha=1 is complete agreement on edges in the subgraph, while alpha=0 is complete independence." So the source may be a part of the target, but the source cannot contain things the target lacks (r <= n; every source node maps one-to-one into a target node). The translator family is "all mappings from the r source nodes to the n target nodes" (3.1).
- The paper states the asymmetry as a design choice: "our requirements from source and target language are not symmetric: it would be unreasonable (and unnecessary) for our framework to assume that any sentence in the target language could be expressed in the source language" (related work, Appendix F).
- Common nonsense model: overlap is "common ground", a shared random removed set; "tau and rho are defined to be uniform over T~=T\S, P~=P\S" with "T subset of P" (1.1, 3.2). The prior's support contains the translated source's support.
- **What is proved:** error falls as agreement alpha rises. KG: err = O(log n/(alpha^2 d) + (1/alpha) sqrt(r log n / m)) (Thm 1.2/3.2). CN: err = O(log|Theta| / (alpha min(m,|T|))) with a matching lower bound up to a constant (Thms 3.4, 3.5).
- **Left open:** both sides having items the other lacks (the source cannot contain what the target lacks here); a sweep of divergence between two worlds; behaviour at small divergence. Not addressed in sections 2-4. Alpha is a model parameter, not a measured divergence between simulated worlds.

## Main results
- Thm 3.2 (KG): with probability >= 1-delta, err <= max( 64/(alpha^2 p q^2 r^2) ln(6 n^r/delta), (2/(alpha q)) sqrt((2/m) ln(6 n^r/delta)) ).
- Thm 3.4 (CN): err <= (6/alpha) max(1/m, 16/|T|) ln(6|Theta|/delta). Thm 3.5: matching lower bound.
- What the bound depends on: sample count m, agreement alpha, language complexity (average degree d, or |T|), and translator description length log|Theta|. "More complex languages require less common ground" (Contributions). The first KG term "does not decrease with the number of samples".
- Experiments: KG with r=9, n=10, d about 5 (Fig. 4); accuracy 0.10+/-0.05 at r=4, 0.74+/-0.08 at r=7, 1.00+/-0.00 at r=10 as m goes to infinity. The result is on synthetic graphs only.

## Points that bear on the project
- Unpaired alignment is analysed with a prior over target text and no paired data: "oracle access to prior rho" (1.1). The prior stands in for a trained target-language model; no second stream of observations.
- Residual error at infinite data is attributed to ambiguity: "multiple triangles in the source and target graphs that lead to ambiguities" (1.1, after Thm 1.2). This is described informally and not tied to graph automorphisms.
- Plausible ambiguities are defined by a relabelling whose translations keep non-zero prior probability, with threshold gamma: "Pr_{y~tau}[rho(pi_theta(y))=0] <= gamma" (A.1). This is a thresholded rather than graded quantity.
- The error bound is on the total fraction wrong, not per item, so nothing predicts which items are swapped.
- Overlap is one-sided (source within target; r <= n), with agreement alpha on the shared edges (1.1, 3.1).

## Could not determine
- Whether appendices B-E (proofs, experiment details) say more about ambiguity structure, symmetric graphs, or lower-bound constructions beyond the one-line sketch; they were not read in full.
- Whether the "multiple triangles" ambiguity is formalised anywhere beyond the informal remark.
