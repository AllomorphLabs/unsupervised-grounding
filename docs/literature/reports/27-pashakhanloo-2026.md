# Source 27: Stimulus symmetries can confound representational similarity analyses

- **Read:** full text from the raw arXiv HTML page (converted to plain text; 128,243 characters after stripping markup): main text §1-8 and Appendices A-G, including App. A.4 (alignment between two RSMs), App. B (gauge-invariance proofs, similarity matching), App. E (Cui et al. deconfounding), App. F (experimental details) and the figure captions. Quotes are checked against this text and are verbatim.
- **Version:** arXiv 2605.21324v2, 02 Oct 2026 (Pashakhanloo and Zavatone-Veth).

## What it does
It asks whether representational similarity matrices (RSMs) can differ between representations that compute the same function. The abstract says "symmetries in network inputs can confound RSM-based analyses." It starts from a toy ring-tuned ReLU population with a gauge variable (the preferred-angle offset phi), then covers autoencoders trained on Gaussian data, rotated Kuzushiji-MNIST and pretrained vision models. The introduction says "stimulus symmetries generate families of functionally equivalent representations that are not, in general, related by an orthogonal transformation in representation space, and therefore have distinct RSMs."

## Data and pairing
- Modalities or data sources aligned: none aligned as such. It compares RSMs and CKA across trained network runs. Data are an analytic ring toy model, Gaussian data, rotated Kuzushiji-MNIST (180 rotations of one image, 1000 trained realisations) and ResNet-18, ConvNeXt-Tiny and DINOv2-S/14-reg.
- Same data, different data or different modalities? Same stimuli and same task for all compared runs, with different random realisations.
- **Is any paired data used:** not an alignment setting. RSMs are computed over the same stimuli in every run, so stimuli are implicitly paired across runs. CKA is plotted for pairs of runs against gauge difference (Fig. 7h). No unpaired matching is attempted.
- Ground truth: exact in the toy model (phi is known by construction). For trained networks phi is estimated: "we estimate phi by Fourier-transforming the envelope of the RF curves, and extracting the phase associated with the dominant frequency" (§7). Scored by correlation (Pearson r = 0.76 between normalised off-diagonal RSM and absolute phase).

## Symmetries and errors
- Symmetries or unresolvable ambiguities: yes. Definition (§3.1, Eq. 3): a compact group G acts on stimulus space and the stimulus distribution is invariant under it. Gauge transformation (§3.2, Eq. 4): (g.rho)(A|x) = rho(A|g^-1.x). Footnote 1: "here the gauge is observable but not functionally relevant". §3.3: RSMs are invariant "if and only if there exists an orthogonal matrix O\in\mathcal{O}(n), depending on the group element g but not on x" relating the encodings; "gauge transformations need not induce orthogonal transformations of the representation, meaning that equivalence up to a gauge does not imply equivalence of RSMs."
- **Predicts in advance which items are confused:** no, not in the alignment sense. The toy-model RSM dependence on phi is derived in closed form (e.g. n=4, rho(phi) = sin phi cos phi). Trained networks are shown after the fact; the pretrained-model result is called "an existence proof."
- Measures which items get confused: not as confusions. It measures RSM variability (Delta = (2/n)tan(pi/n) for the toy model, §4) and its relation to gauge, and shows CKA falls with gauge difference (r = -0.91). Reconstruction loss does not track gauge (r = 0.03).
- Near-symmetries, graded confusion, breaking: partly. §3.2: "If a downstream computational task itself breaks the symmetry, then the gauge is no longer functionally-irrelevant with respect to that task... Then, the gauge is fixed by the task structure." (§3.2; the example is recognising a rotated image where the four cardinal orientations matter) Pretrained models are noted as not exactly rotation-invariant: "the object recognition tasks on which these models were trained do not respect exact rotation invariance." §3.4: noise "does not generically render gauge transformations functionally-relevant. It does so only when the noise model itself introduces symmetry-breaking structure", e.g. statistics that "depend directly on absolute stimulus coordinates". App. B.3: the finite-sample similarity-matching loss "could in principle break the symmetry" but "can remain nearly gauge-independent" (Fig. S3). App. C notes an approximate (not exact) equivalence between changing receptive-field width and rescaling the input. No experiment breaks a symmetry to fix the gauge, and no graded scoring of near-symmetries or violation rate is stated.

## Partial overlap
Not stated as a study. Related remarks: the choice of trial stimuli "could either mask or exaggerate the gauge-dependence," and equality of finite RSMs "is not in general sufficient to show orthogonal equivariance on the full stimulus space."

## Main results
- Toy RSM (Eq. 2): off-diagonals up to 1/2, or purely diagonal, depending on phi (§2, §4).
- Variability falls as O(n^-2) at fixed tuning width (§4, App. C).
- SGD can collapse neurons onto effectively four neurons, and an L1 penalty can silence all but four (§5, Figs. 4-5). The constraints of energy minimisation and non-negativity "may not be sufficient to select a unique RSM" (App. C.5). A similarity-matching loss is gauge-invariant (App. B.3, Eq. 66), so it cannot fix the gauge.
- Gauge dependence appears in trained Kuzushiji-MNIST autoencoders and, via RSM offsets, in pretrained vision models (§7, Figs. 7-8).
- §8: "one must design a metric that is invariant to the symmetry transformations." App. E: Cui et al. (2022) deconfound CKA "by linearly regressing out components of the RSM that are inherited from the input-space kernel"; this "cannot in general remove the gauge-dependence of the RSM, even if one can measure the population kernel", because the method "subtracts off a gauge-invariant constant matrix". App. A.4: raw and centred kernel alignment between two four-neuron RSMs are gauge-dependent, with a minimum of sqrt(2/3), about 0.82. §6 (spheres): the RSM has d(d-1)/2 independent gauge-dependent entries (Eq. 17).

## Points that bear on the project
- It defines stimulus symmetry as a group acting on stimuli that leaves the stimulus distribution invariant (§3.1, Eq. 3). That is a symmetry of the data distribution, not of world dynamics or automorphisms of a rule system.
- It shows that functionally equivalent representations differ by a gauge that changes RSM-based similarity (§3.3), so RSM and CKA comparisons are affected by symmetry. Prediction is analytic for the toy model only.
- When a task breaks the symmetry, "the gauge is fixed by the task structure" (§3.2). This is a statement about symmetry breaking, with no experiment on it anywhere in the paper.
- Approximate invariance is mentioned only qualitatively (pretrained models are not exactly rotation-invariant; noise; finite-sample loss); no violation-rate-style graded measure is stated.
- The suggested remedy is a symmetry-invariant metric: "one must design a metric that is invariant to the symmetry transformations, which in general requires knowledge of the stimulus space" (§8). Cui et al.-style deconfounding does not provide this (App. E).
- Partial overlap of the two sides is not studied.

## Could not determine
- Whether a symmetry-breaking or graded-symmetry experiment exists: none found in the full text.
- Nothing on unpaired alignment, confusion matrices or partial overlap appears; those questions do not arise in the paper.
