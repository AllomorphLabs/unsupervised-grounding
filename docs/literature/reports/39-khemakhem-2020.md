# Source 39: Khemakhem, Kingma, Monti & Hyvärinen (2020), Variational autoencoders and nonlinear ICA: a unifying framework

- **Read:** full text, arXiv 1907.04809v4 (raw PDF, extracted to plain text); quotes verbatim.
- **Version:** AISTATS 2020, PMLR 108. The arXiv version adds a corrigendum: "The published version of this paper claimed that the identifiability result extends to the case with discrete observations. Unfortunately, after publication, we found an error in the proof for the discrete case".

## What it says
- **Identifiability as an equivalence class** (Definition 1): a model is "identifiable up to ∼ ... The elements of the quotient space Θ /∼ are called the identifiability classes."
- **Result** (Theorems 1-3): with a conditionally factorised prior given an auxiliary variable u, latents are recovered "up to a linear invertible transformation ... and point-wise nonlinearities", reduced under further conditions to "a permutation and a pointwise nonlinearity of the original latents".
- **Why it fails without u** (Section 2.3): "any model with unconditional latent distribution pθ(z) is unidentifiable"; "applying a rotation keeps its distribution the same."
- **The leftover permutation** is treated as harmless and undone in evaluation ("We then solve a linear sum assignment problem ... thus reversing any permutations", 5.1); it is not predicted. Symmetries of a data-generating world, near-symmetries and graded identifiability: not stated.

## Relevance
The standard citation for identifiability up to permutation in nonlinear ICA and identifiable representation learning, and for defining identifiability as recovery up to an equivalence class, which is the form of H3's exact-symmetry claim. The project differs in that its residual group comes from a world's dynamics and predicts which entities are confused, in alignment of two separately trained models with no pairs. Because of the corrigendum, cite it for the concept only, not for discrete observations.
