# Source 24: Identifiability of latent-variable and structural-equation models (review)

- **Read:** Full text of the arXiv HTML version, converted to text (abstract, Sections 1-8, Appendix A heading and proof outline). Sections 3-4 (linear ICA and SEM proofs) and Section 6 (nonlinear SEM) were skimmed rather than read line by line; Sections 1, 2, 5 and 7 were read in full. Not read: the reference list beyond scanning.
- **Version:** arXiv:2302.02672v2 [stat.ML], 3 May 2023 (published in Annals of the Institute of Statistical Mathematics, 2024).

## What it does
A review of identifiability theory for latent-variable models (factor analysis, linear and nonlinear independent component analysis, ICA) and for structural-equation models. It asks when the parameters or latent variables of a model can be recovered uniquely from data, and which indeterminacies remain. Linear Gaussian models are unidentifiable because of rotational symmetry; non-Gaussianity fixes the linear case; for nonlinear models, time structure or auxiliary variables are needed. It is expository (a proof of linear ICA and a proof sketch of nonlinear ICA), not an experimental paper.

## Data and pairing
- Modalities or data sources aligned: not applicable. The paper concerns recovering latent variables from observations x = f(s); no alignment between two trained models is studied.
- Same data or different: not stated. One mention of transfer: "Khemakhem et al., 2020b propose some theory on how identifiable representations would be particularly useful for transfer learning" (Sec. 7.1.2).
- **Is any paired data used:** not applicable. Auxiliary variables (segment index, subject index) are observed alongside the data in the identifiability theory, but nothing is paired across two models.
- Known ground truth: not applicable; the paper is theory. Identifiability is "a property of the probabilistic model and not of any particular estimation method" (Sec. 2).

## Symmetries and errors
- Ambiguities discussed: "the Gaussian distribution exhibits a rotational symmetry when the covariance matrix is identity ... In practice, we could rotate the factors s by any orthogonal matrix, and compensate for that by rotating the columns of U by the inverse, and the data distribution would stay the same" (Sec. 2). For ICA: "the ordering of the components is not identifiable ... each component can only be estimated up to linear scaling (and sign)" (Sec. 3.1). Causal direction in the Gaussian case: "the situation is completely symmetric" (Sec. 1.3).
- **Predicts in advance which items will be confused:** no. It states the indeterminacy class of each model (permutation, scaling, rotation, pointwise transformation), not item-level predictions.
- Measures which items get confused: not stated.
- Near-symmetries, graded confusion, breaking a symmetry: breaking a symmetry is the central device, in the sense of replacing a symmetric model by an asymmetric one: "assuming the components to be non-Gaussian breaks the rotational symmetry just described and leads to an identifiable model" (Sec. 3). Graded or approximate identifiability: not stated. The strict definition "may be limiting in some cases. In practical scenarios, we may want to introduce identifiability with slightly relaxed definitions, such as identifiability of parameters up to an equivalence class" (Sec. 2). On relaxing a Jacobian constraint it says only that "some relaxations" are an open question (Sec. 5.4).

## Partial overlap
Not stated. The nearest content is the noisy-mixing generalisation and the note that noise "cannot be completely removed" (Sec. 2), which is not about two sides holding different things.

## Main results
- Sec. 3.2, Theorem 1: linear ICA is identifiable with non-Gaussian independent components, up to permutation and scaling (the matrix "has exactly one non-zero entry in each row and each column").
- Sec. 5.1: i.i.d. nonlinear ICA is unidentifiable: "for any x1,x2, one can always find a function g(x1,x2) which is independent of x1" (Darmois construction).
- Sec. 5.2: with temporal dependencies, "the model was proven to be identifiable, up to monotonic pointwise transformations of the components" (Hyvärinen and Morioka, 2017). With nonstationarity or auxiliary variables, components are recovered "up to a nonlinear, pointwise but not necessarily monotonic, function of the components; for example, the only squares of the components can be recovered in the simplest models." Sec. 5.3 sketches the proof: with enough segments, "q~i(g~i(x)) = qj(gj(x)) = qj(sj) for some permutation of the indices i,j".

## Points that bear on the project
- Time structure is what makes nonlinear latent variables identifiable: "if the observed data x are obtained as i.i.d. samples, i.e. there is no temporal or similar structure in the data, the model is seriously unidentifiable" (Sec. 1.2); "temporal dependencies can provide much more information since now the components are independent over any lags" (Sec. 5.2). This is a general statement that dynamics constrain the ambiguity, but the paper's remaining ambiguities are permutation and pointwise transformations of independent components, not automorphisms of a world's dynamics.
- Indeterminacy as symmetry of the model: the Gaussian case is described as a rotational symmetry of the density that leaves the data distribution unchanged (Sec. 2, Eq. 5). The paper treats identifiability as the removal of such symmetries by extra structure (non-Gaussianity, time dependence, auxiliary variables).
- Permutation is a residual indeterminacy even with full temporal or auxiliary information: "we obtain the components up to the pointwise nonlinear transformation" and "for some permutation of the indices" (Sec. 5.3). The theory gives no way to say which permutation, and treats ordering as "not identifiable, or even defined by the model" (Sec. 3.1).
- Interchangeable components with identical statistics are a stated failure case in earlier work: Sprekeler et al. (2014) required that "the sources must have different statistical properties, which is rather unrealistic in many cases" (Sec. 5.2). Hyvärinen and Morioka's results need sufficient variability across segments (full-rank condition on the alpha matrix, Sec. 5.3).
- Hidden Markov structure is covered: nonstationarity "can be subsumed as a case of temporal dependencies by assuming that the apparent nonstationarity stems from a hidden Markov model" (Sec. 5.2), with identifiability for "very general temporal dependencies" (Hälvä et al., 2021). Identifiability here is of continuous independent components within one model, not of a mapping between two separately trained models.

## Could not determine
- Whether any result in the paper addresses approximate or graded identifiability (the text does not state one).
- Details of the nonlinear SEM results in Section 6 and the linear SEM proofs in Section 4, which were not read closely.
