# Source 38: Hyvärinen & Oja (2000), Independent component analysis: algorithms and applications

- **Read:** full text of the authors' preprint (31 pages), https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf, extracted to plain text; quotes verbatim from that text. The preprint's page numbers differ from the journal's.
- **Version:** *Neural Networks* 13(4-5):411-430, 2000 (as printed in the preprint's header).

## What it says
- **The ambiguities of ICA** (Section 2.2): "We cannot determine the variances (energies) of the independent components." "We cannot determine the order of the independent components." A permutation "can be substituted in the model to give x = AP-1Ps", and the sign remains ambiguous.
- **Why the data cannot resolve them** (2.2): "both s and A being unknown, we can freely change the order of the terms in the sum in (5), and call any of the independent components the first one."
- **Identifiability condition** (3.3): "The fundamental restriction in ICA is that the independent components must be nongaussian for ICA to be possible." With Gaussian components, "we can only estimate the ICA model up to an orthogonal transformation."
- **Near-ambiguities** (nearly Gaussian components, graded loss of accuracy): not stated.

## Relevance
The textbook precedent for "identifiable only up to a group": the model is recovered only up to permutations and sign/scale of its components (and, for Gaussian components, the whole orthogonal group). It supports the exact-symmetry part of H3 as a general principle; it says nothing about near-symmetries or about predicting which components are confused.
