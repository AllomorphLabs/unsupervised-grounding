# Source 30: Ravindran & Barto (2003), SMDP homomorphisms

- **Read:** IJCAI 2003 paper in full (pp. 1011-1017, text extracted from the PDF). From the thesis (Ravindran, UMass Amherst, 2004; PDF text extracted): Section 3.3 (MDP homomorphism), Section 4.1.1 (symmetry groups / automorphisms), the permutation-automorphism definition in Section 4.2.3, and Section 4.3 (approximate and bounded approximate homomorphisms, Theorem 8). Other thesis chapters not read. Extraction garbled some symbols (primes, Greek letters, summations); quotes below are from the readable text, and where a formula is garbled I say so.
- **Version:** IJCAI-03, pp. 1011-1017; thesis dated 2004 (page numbers below are the thesis's own).

## What it does
Defines a homomorphism between (semi-)Markov decision processes as a map on state-action pairs that preserves the transition and reward structure, and uses it to define abstraction and minimisation of decision problems. Symmetries of an (S)MDP are defined as its automorphisms, which form a group. The paper applies this to factored MDPs and to hierarchical options. The thesis adds approximate homomorphisms (averaged dynamics) and a bound on the value lost by acting on an approximate image.

## Data and pairing
- Modalities or data sources aligned: not applicable (a formal framework for decision processes; no learned models or data streams).
- Models trained on the same data, different data, or different modalities: not applicable.
- **Is any paired data used:** not applicable.
- Ground truth for the alignment: not applicable.

## Symmetries and errors
- Symmetries and automorphisms, paper Section 3: "An SMDP isomorphism from an SMDP M to itself is an automorphism of M. The set of all automorphisms of an SMDP M, denoted by AutM, forms a group under composition of homomorphisms. This group is the symmetry group of M."
- Thesis Section 4.1.1 (p. 41): "when two MDPs are isomorphic, it means that the MDPs are the same except for a relabeling of the states and a state-specific relabeling of the actions." For an isomorphism, "P(s, a, s') = P'(f(s), g_s(a), f(s'))" (as extracted; primes dropped by the extraction).
- Thesis, object interchangeability (p. 40): "these classes of symmetry arise when you can replace some objects in the world with other similar objects and the dynamics of the world does not change as far as achieving your primary objective is concerned... our definition of symmetry treats object interchangeability the same way as it would reflection or rotation."
- **Predicts in advance which items will be confused:** no. Symmetric state-action pairs are shown to have equal optimal values (thesis Corollary 2, as quoted: "Q*(s1, a1) = Q*(s2, a2)"), but nothing about errors of any alignment.
- Measures which items get confused: not stated.
- Near-symmetries, graded confusion, breaking a symmetry: see next bullet and "Main results". Breaking a symmetry: not stated.
- Approximate symmetry, thesis Section 4.3 (p. 58): "we frequently encounter problems for which we can derive useful 'approximate' reduced models by employing relaxed notions of equivalence. We construct these approximate models by aggregating together states and actions that differ slightly in their dynamics." Example (Fig. 4.5): "The problem is approximately symmetric about the NE-SW diagonal." Paper Section 7: "The homomorphism conditions (1) and (2) are very strict conditions that are often not met exactly in practice. One approach is to relax the homomorphism conditions somewhat and allow small variations in the block transition probabilities and rewards."

## Partial overlap
- Two sides with different sets of things: not stated. The nearest idea is a "partial homomorphism", defined only on part of the state-action set (paper Section 6.3: "the homomorphism conditions are applicable only to states in the rooms"). This is within one SMDP, not between two worlds.

## Main results
Definitions (quoted below), plus: if two state-action pairs have the same image under a homomorphism they have the same optimal value (paper Section 4; thesis Theorem on optimal value equivalence); a subgroup of Aut_M induces a homomorphic equivalence, so "we can model symmetric equivalence as a special case of homomorphic equivalence" (paper Section 3); and Theorem 8 (thesis p. 62), a bound on value loss for approximate homomorphisms.

**Exact definitions (the formal precedent).**
- Paper Section 3, SMDP homomorphism: "An SMDP homomorphism h from an SMDP M = (S, A, Psi, P, R) to an SMDP M' = (S', A', Psi', P', R') is a surjection from Psi to Psi', defined by a tuple of surjections (f, g_1, g_2, ..., g_n), with h((s, a)) = (f(s), g_s(a)), where f : S -> S' and g_s : A_s -> A'_f(s) for s in S, such that for all s, s' in S, a in A_s and for all N in IN: P'(f(s), g_s(a), f(s'), N) = sum over s'' in [s']_f of P(s, a, s'', N) (1); R'(f(s), g_s(a), N) = R(s, a, N) (2)." (Transition-sum symbols reconstructed from garbled text.) Here Psi is the set of admissible state-action pairs; N is the transition time.
- Paper Section 3: "Condition (1) says that the transition probabilities in the simpler SMDP M' are expressible as sums of the transition probabilities of the states of M that f maps to that same state in M'. This is the stochastic version of the standard condition for homomorphisms of deterministic systems that requires that the homomorphism commutes with the system dynamics."
- Paper Section 3, MDP version: "An MDP homomorphism is similar to an SMDP homomorphism except that the conditions (1) and (2) apply only to the states and actions and not to the transition times."
- Thesis Section 3.3 (p. 18), MDP homomorphism: "P'(f(s), g_s(a), f(t)) = T(s, a, [t]_Bh|S) (3.1); R'(f(s), g_s(a)) = R(s, a) (3.2)", where T is the block transition probability into the class of t. The thesis restates commutation as: "the aggregation hP_sa is the same distribution as P'_f(s) g_s(a) for all (s, a) in Psi."
- Paper Section 3, isomorphism and automorphism: "An SMDP homomorphism h ... is an SMDP isomorphism from M to M' if and only if f and g_s, s in S, are bijective." "An SMDP isomorphism from an SMDP M to itself is an automorphism of M." The symmetry group is Aut_M, as quoted above.
- Thesis p. 41 (isomorphism): "property (1) of a homomorphism reduces to a simpler form in this case: P(s, a, s') = P'(f(s), g_s(a), f(s')) for all s, s' in S and a in A_s." Reward: R(f(s), g_s(a)) = R(s, a) for automorphisms.
- Thesis Section 4.2.3 (p. 55), permutation automorphism: "a bijection on Psi defined by a tuple of bijections (f, {g_s}), with h(s, a) = (f(s), g_s(a)), where f is a valid permutation on S ... such that P(f(s), g_s(a), f(s')) = P(s, a, s') ... R(f(s), g_s(a)) = R(s, a)." The state is a feature vector, and the permutation acts on the features.
- Relabelling is state-dependent for actions: "This state-dependent recoding of actions is a key innovation of our definition."
- Randomness: the definitions are stated for stochastic P (transition probabilities must match), so automorphisms preserve probabilities, as in the project's wording. Rewards are preserved as well.

**Approximate homomorphisms.**
- Thesis p. 59, approximate MDP homomorphism: same tuple (f, {g_s}), but "P'(f(s), g_s(a), f(s')) = (1/|[(s,a)]_Bh|) * sum over (q,b) in [(s,a)]_Bh of T(q, b, [s']_Bh|S) (4.4); R'(f(s), g_s(a)) = (1/|[(s,a)]_Bh|) * sum over (q,b) in [(s,a)]_Bh of R(q, b) (4.5)". The image dynamics are the simple average over the aggregated pairs; "if h is a homomorphism ... each of the block transition probabilities we compute above are equal to one another."
- Measures of how far the conditions fail (thesis p. 62; formulas partly garbled in extraction): K_r = max over s in S, a in A_s of |R(s,a) - R'(f(s), g_s(a))|; K_p = max over s, a and blocks [s1]_f of |T(s, a, [s1]_f) - P'(f(s), g_s(a), f(s1))|; Delta r = the range of the image reward function (max minus min).
- Theorem 8 (thesis p. 62): the max-norm difference between the optimal value function in M and the value function of the policy lifted from the image is bounded by an expression, with factor 2/(1 - gamma), that is linear in K_r and in Delta r times K_p (exact form garbled; "This result holds only for values of gamma < 1"; when gamma is 1 "it is possible to construct examples where the error is unbounded").
- Thesis p. 64-65, bounded approximate homomorphism: the image is a bounded-parameter MDP with "P'(f(s), g_s(a), f(s')) = [min over t in [s]_Bh|S of T(t, a, [s']_Bh|S), max over t of T(t, a, [s']_Bh|S)]", and likewise a reward interval. "if the block transition probabilities do not differ, then the above definition reduces to that of a MDP homomorphism."
- Paper Section 7 attributes the bounded version to "Bounded-parameter MDPs developed by [Givan et al., 2000]".

## Points that bear on the project
- The project's "relabellings that commute with the dynamics" matches the definition of an automorphism as an isomorphism of M to itself with bijective f and g_s, on a stochastic P that must be preserved: "P(s, a, s') = P'(f(s), g_s(a), f(s'))".
- The symmetry group is the set of all automorphisms: "This group is the symmetry group of M." The thesis treats "object interchangeability" as an automorphism of the same kind as a reflection.
- The thesis has the permutation automorphism acting on a feature-vector state, the case closest to a world of interchangeable entities (Section 4.2.3).
- Approximate symmetry is defined by averaging the dynamics over the aggregated class and measuring the gap with K_p (max absolute difference of block transition probabilities) and K_r (max reward difference). It is not a violation rate over trajectories, and it is not related to any confusion or alignment error. The measure is a worst-case maximum, not a frequency.
- The framework has no notion of a graded rate of failure per relabelling, and nothing about which entities an unsupervised method would confuse.

## Could not determine
- Thesis chapters outside symmetry and approximate homomorphisms were not read.
- Exact typeset form of Theorem 8 and of K_p (symbols garbled in the extracted text); the structure is given above.
