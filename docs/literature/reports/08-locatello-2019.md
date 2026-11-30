# Source 8: Locatello et al. (2019), impossibility of unsupervised disentanglement

- **Read:** full text from the arXiv HTML (main text, Sections 1-6, Appendix A proof; appendices B-J skimmed by search only for "pair"/supervision, not read in detail).
- **Version:** arXiv 1811.12359v4, 18 Jun 2019 (ICML 2019).

## What it does
It asks whether unsupervised learning can recover a data set's true independent factors of variation ("disentangled" representations). Theorem 1 shows this is impossible for arbitrary generative models. The authors then train more than 12,000 VAE-based models (six methods, six metrics, seven image data sets) and study how well disentanglement can be learned and selected without labels. It is not an alignment paper.

## Data and pairing
- Modalities or data sources aligned: none; single-model representation learning on images (dSprites, Shapes3D, Cars3D and others).
- Same data, different data, or different modalities? Not applicable (one model per run).
- **Is any paired data used?** No alignment is done. Supervision enters only through model selection: "good trained models seemingly cannot be identified without access to ground-truth labels" (Sec. 1).
- Known ground truth and scoring: factors of variation are known and scored with six disentanglement metrics (BetaVAE, FactorVAE, MIG, DCI, Modularity, SAP).

## Symmetries and errors
- Ambiguities that cannot be resolved: yes, in the form of equivalent generative models. "Since the (unsupervised) disentanglement method only has access to observations x, it hence cannot distinguish between the two equivalent generative models and thus has to be entangled to at least one of them." (Sec. 3). The ambiguity is a family of bijections f, built with an orthogonal matrix, that preserve the latent's marginal distribution. The words symmetry, isometry and automorphism are not used about it.
- **Does it predict which items will be confused?** No.
- Measures which items are confused? No.
- Near-symmetries, graded confusion, breaking a symmetry? Not stated.

## Partial overlap
Not stated.

## Main results
- Theorem 1 (Sec. 3, proof in App. A): "For d>1, let z~P denote any distribution which admits a density p(z)=prod p(z_i). Then, there exists an infinite family of bijective functions f: supp(z)->supp(z) such that df_i(u)/du_j != 0 almost everywhere for all i and j (i.e., z and f(z) are completely entangled) and P(z<=u)=P(f(z)<=u) for all u (i.e., they have the same marginal distribution)."
- Scope caveat: "Theorem 1 only applies to factorized priors; however, we expect that a similar result can be extended to non-factorizing priors." (footnote 3).
- Reading of the theorem: "Theorem 1 clearly shows that inductive biases are required both for the models (so that we find a specific set of solutions) and for the data sets (such that these solutions match the true generative model)." (Sec. 3).
- Empirical: "random seeds and hyperparameters seem to matter more than the model choice", and no evidence that disentanglement lowers downstream sample complexity (Sec. 1, 6).

## Points that bear on the project
- The theorem rests on observations alone: "Any one of these models could be the true causal generative model for the data, and the right model cannot be identified given only the distribution of x." (Sec. 3).
- The authors say real worlds may have exploitable structure: "real world generative models may have a certain structure that could be exploited through suitably chosen inductive biases." (Sec. 3). The impossibility is therefore stated for arbitrary models, and the text does not say it holds for every real data set.
- Inductive biases are needed on both sides, models and data sets (quote above); the paper does not say what biases suffice.
- Recommended settings that go beyond static unsupervised learning: "(i) disentanglement learning with interactions, (ii) when weak forms of supervision e.g. through grouping information are available, or (iii) when temporal structure is available for the learning problem." (Sec. 6). Of the temporal case: "particularly interesting given recent identifiability results in non-linear ICA."
- On causal structure: "One potential approach to include inductive biases ... is the concept of independent causal mechanisms and the framework of causal inference." (Sec. 6). Dynamics as a bias is not developed beyond this.

## Could not determine
- Appendices B-J (method details, per-data-set plots) were not read in detail; nothing in them is claimed here.
- Whether the authors consider symmetry-type ambiguities (such as permutations of factors) as acceptable: not stated in the text read.
