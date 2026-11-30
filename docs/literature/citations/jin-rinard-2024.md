# Citation check: Jin & Rinard (2024)

- **Read:** full text of the arXiv HTML version (arXiv 2305.11169), converted to plain text. The ICML 2024 proceedings page was not separately opened; the arXiv text is the same paper.
- **Link checked:** the arXiv link works. The proceedings URL was not fetched.

## Claims

### 1. "Models trained on form encode world state, found with supervised probes; probes can over- or under-report it" (row: World representations in sequence models, Jin & Rinard, 2024)
- **Verdict:** Supported with a caveat. The first two parts are supported. "Over-report" is supported. "Under-report" is not something this paper shows.
- **Evidence:**
  - Form only, found with probes: "We train an LM on example programs preceded by several input-output examples, then use small classifiers to probe the LM's hidden states for (abstractions of) the intermediate states in the program execution. Despite the text of the training corpus encoding only input-output behavior, we find the probe's ability to extract intermediate states undergoes a phase transition during training" (Section 1). The probed states are "unobserved, intermediate grid world states" (Abstract).
  - Over-reporting: "one possible explanation for the results in Section 3 is that the LM states contain a (purely syntactic) record of the inputs and generated program, from which the probe learns to generate the abstract interpretation." (Section 1, "Semantic probing interventions"). Their control, probes trained on alternative semantics, gave lower accuracy, so a "statistically significant portion of the observed semantic content from Section 3 cannot be explained as the probe learning semantics" (Section 4). Early in training the probe's apparent content "disappears post-intervention" (Section 4), which shows a naive probe over-reporting. On capacity: nonlinear probes "are more likely yield false positives due to having more capacity to learn the task" (Section 6).
  - No search of the text found any claim that probes miss state the model holds.
- **Suggested wording:** "Models trained on form alone encode world state, found with supervised probes; a probe can also report structure it learned itself rather than structure in the model, so a control is needed (Jin & Rinard, 2024)." Move any under-reporting point to a different source. Note also that the "form" here is input-output examples plus programs, a program-synthesis task and not natural-language text.

## Anything else the proposal should know
- The paper's "semantic probing intervention" (re-supervising probes on alternative semantics, such as a flipped one) is a probe-capacity control that may be relevant to H1's controls: "if this were true, we should be able to supervise a new probe to interpret the (hypothetical) syntactic record according to an appropriately chosen set of alternative semantics and achieve accuracies similar to the original semantics." (Section 1).
- The reading is explicitly hedged: "results that are consistent with the emergence of representations of formal semantics" (Section 1), and the controlled content is only "a statistically significant portion" of the total (Section 4).
- Venue and year (ICML 2024, PMLR 235) match the proposal's citation as given.
