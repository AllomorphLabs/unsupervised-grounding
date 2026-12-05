# Source 41: Ravindran & Barto (2004), Approximate homomorphisms: a framework for non-exact minimization in Markov decision processes

- **Read:** full text (10 pages), https://all.cs.umass.edu/pubs/2004/ravindran_b_KBCS04.pdf (byte-identical to the author's copy), extracted to plain text; formulas reconstructed from the PDF where symbols did not extract.
- **Version:** Proceedings of the Fifth International Conference on Knowledge Based Computer Systems (KBCS 2004). The PDF itself does not state the venue; it is established from the archive location and from later papers that cite it. Page numbers: not established.

## What it says
- **Image dynamics** (4.1): "The most straight forward choice for the dynamics of the reduced model is a "weighted" average of the dynamics of the state-action pairs that belong to the same equivalence class."
- **Error measure** (4.2): "Kp is the maximum difference between the actual block transition probabilities and the aggregate transition probabilities"; with a reward term Kr, it bounds the value lost by lifting the image's optimal policy.
- **Approximate symmetry** appears only as motivation ("The problem is approximately symmetric about the N E-SW diagonal", Fig. 2) and future work ("combining partial knowledge of symmetries of the system with the above framework", 5); no approximate automorphism is defined or measured. Exact MDP symmetries are deferred to Ravindran & Barto (2002, 2003).
- **Learning, confusion, identifiability:** not stated beyond motivation.

## Relevance
The closest precedent for scoring how far a relabelling or aggregation is from commuting with an MDP's dynamics, by a total-variation-type discrepancy. It differs from the violation rate: a worst case over states rather than a visit-weighted mean, against an averaged image model rather than the relabelled kernel, at block level, with rewards. It predicts value loss, not confusion.
