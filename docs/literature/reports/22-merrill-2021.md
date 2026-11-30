# Source 22: Merrill et al. (2021), provable limits of learning meaning from form

- **Read:** Full text from the ACL Anthology PDF (pp. 1047-1060): main text, Appendix A (multiple worlds), B (other relations), C (old definition). Figures 3-6 are code listings that did not extract as text; their captions were read.
- **Version:** TACL vol. 9, 2021 (camera-ready, published 9/2021). Not the arXiv version.

## What it does
It asks whether a system that sees only strings, plus an "assertion" oracle, can learn what the strings mean. Meaning is a denotation function over expressions in context. The oracle says whether two expressions have the same value in a given context. The paper defines "emulation": the system builds a representation of each expression that preserves equivalence. It proves emulation is possible for "strongly transparent" languages and impossible for a constructed class where an expression can take different values in different contexts. It is a pure theory paper: no models, no data, no experiments.

## Data and pairing
- Modalities or data sources aligned: none. Only strings plus an abstract oracle for equivalence (Definition 2).
- Are the models trained on the same data, on different data from the same source, or on different modalities? Not applicable. No models are trained; the "system" is an oracle Turing machine.
- **Is any paired data used:** not applicable. The oracle takes the place of corpus statistics: "we imagine that, with sufficiently large amounts of data, the frequencies of strings in L carry enough signal such that the language model objective 'supervises' access to the oracle" (Sec. 3). The oracle gives form-to-form equivalence, not form-to-world pairing. The paper says the oracle cannot observe world state: "there is no way for the model to observe the grounding world state using only an assertion oracle" (Sec. 6).
- Is there a known ground truth for the alignment, and how is it scored? Not applicable. The denotation function is the ground truth, and emulation must match it exactly (no performance errors, Sec. 6).

## Symmetries and errors
- Does it discuss symmetries, isometries, automorphisms, or ambiguities that alignment can't resolve? Not in the project's sense. It discusses underdetermination of meaning by assertions. "Isomorphic" is used only for a representation preserving equality: "emulate representations that are isomorphic to underlying meaning under important semantic relations like equivalence" (Sec. 3). Appendix A.2 shows equivalence can be "mathematically underspecified": "L(e, e' | c) = 1 is consistent with either [equality] or [inequality] of the modal denotations" (Theorem 4).
- **Does it predict, in advance, which items will be confused?** No.
- Does it measure which items get confused, and relate that to any property of the data? No. Nothing is measured.
- Anything resembling near-symmetries, graded confusion, or breaking a symmetry? Not stated. Emulation is all-or-nothing; the paper lists as future work "a probabilistic definition" and "an approximate notion of emulation that tolerates performance errors" (Sec. 6, 7).

## Partial overlap
- Not stated. The nearest thing is a class of candidate languages indexed by an unknown m, which the system must disambiguate (Sec. 5.1).

## Main results
- Definition 1 (strong transparency): "L is strongly transparent iff, for all e, c, either [e in context c] = [e in empty context] or [e in c] = null." Bound variables break it (Sec. 2.2).
- Theorem 1 (Sec. 4): "TRANSPARENT is emulatable." The proof takes a canonical form: "the first expression in a lexicographic ordering that the assertion oracle deems equivalent to the target expression."
- Theorem 2 (Sec. 5): "LEQ is not emulatable." The class LEQ is Python-like languages L_m. Every query set is finite, so an adversarial m beyond the largest queried context agrees with all answers. The paper reads this as: "m can be thought of as a cryptographic key enabling linguistic understanding: agents that know m can directly emulate L_m, but agents without it cannot, at least using assertions" (Sec. 5.1).
- Appendix A: with a universal modal quantifier, Theorems 1 and 2 carry over (Theorem 3). With an existential quantifier, equivalence is underspecified (Theorem 4).
- Appendix B, Theorem 5: strong transparency also allows emulating any relation (e.g. entailment), at exponential representation size.

## Points that bear on the project
- Learnability is stated relative to what the form-side signal can determine. For transparent languages the oracle fixes equivalence completely: "meaning ... independent of context" (Sec. 2.2). Where it does not, the result is "impossible" or "underspecified". This is a statement of what the signal fixes, not a prediction of which items are confused.
- Variables and pronouns are named as the obstacle: "assigning variable or function names in Python, or binding pronouns in natural language ... can make emulation impossible" (Sec. 5). The impossibility comes from a hidden parameter m, not from symmetry.
- The claim is limited to form-side information: "there is no way for the model to observe the grounding world state using only an assertion oracle" (Sec. 6). The paper also calls analysing multimodal setups future work: "formalize the power of multimodal setups by analyzing the interactions of oracles enabled by different input modalities" (Sec. 6).
- Meaning here is fixed only up to equivalence of denotation: an emulator need only satisfy "[e] = [e'] iff the representations are judged equal" (Definition 3). It need not recover the referents themselves.
- Denotations "depend only on the linguistic context rather than any external world state" (footnote 6, Sec. 2.1). The paper says the setting differs from truth conditions that depend on world state.

## Could not determine
- The content of Figures 2, 3, 5 and 6 (code listings) beyond their captions and the surrounding proofs.
- Whether the arXiv version (2104.10809) differs in results; Appendix C says the emulation definition was changed since it, but only the TACL text was read.
