# Source 23: Schmidt & Jiang (2024), LAPO: Learning to Act without Actions

- **Read:** full text of the arXiv HTML (abstract, sections 1-7, appendices A.1-A.5 as text; figures are images and were not seen, only their captions)
- **Version:** arXiv 2312.10812v2, 27 Mar 2024 (ICLR 2024)

## What it does
It asks whether action information can be recovered from action-free video alone. LAPO trains an inverse dynamics model (IDM) and a forward dynamics model (FDM) jointly. The IDM sees the frames before and after a transition and emits a latent action. The FDM sees only the past frames plus that latent action, and must predict the next frame. A vector-quantised bottleneck on the latent action forces compression. A latent policy is then behaviour-cloned from the IDM's labels, and a small decoder maps latent actions to true actions. Tested on the 16 Procgen games with an expert-generated video dataset of about 8M frames.

## Data and pairing
- Modalities or data sources aligned: latent actions (from video) to true actions (labels); no language.
- Same data / different data / different modalities? One video dataset; IDM, FDM and policy are all trained on it. The latent-to-true decoder uses a separate small action-labelled set or online interaction.
- **Is any paired data used:** yes, in the final decoding step only. "if a tiny, action-labeled dataset is available, a latent → true action decoder can be learned in a supervised manner" (Sec. 1). Latent-action learning itself uses none: "LAPO does not make use of any labels" (Sec. 1). Amount: "requiring only ∼200 labeled transitions to exceed the performance of 4M steps of regular RL via PPO" (Sec. 1); "a decoder trained on less than 256 labeled transitions matches the performance of a policy trained from scratch for 4M steps" (Sec. 6.2). Online, the decoder is trained on (a_t, z_t) pairs gathered by interaction, plus RL on reward (Sec. 4.3, 5).
- Ground truth and scoring: true actions are known (expert policy) and used only for UMAP colouring ("true action labels are only for visualization, not used for training", Fig. 5) and for downstream returns relative to expert. No quantitative cluster-purity score is reported.

## Symmetries and errors
- Symmetries or unresolvable ambiguities: no formal treatment. The nearest statement is that latent actions are not state-invariant: "the learned latent actions may become conditional on these observations. Intuitively, this means that some latent action z could correspond to different true actions when performed in different states" (Sec. 4.1). Also, "the latent policy actually models the visible effects of an action, not the action itself" (Sec. 6.4).
- **Predicts in advance which items will be confused:** no.
- Measures which items get confused: not as a confusion matrix. Qualitatively: "latent action clusters corresponding to distinct true actions are at times duplicated. For example, in BigFish, each true action sees four latent action clusters—likely reflecting how taking the same true action in different parts of the state-space can have differing effects" (Sec. 6.3). Fragmentation is linked to partial observability: "This split roughly corresponds to environments with higher or lower degrees of partial observability" (Sec. 6.3).
- Near-symmetries, graded confusion, breaking a symmetry: not stated. (Without VQ the latent structure is less simple; "vector quantization has a large impact in simplifying the structure of the latent action space", Sec. 6.3.)

## Partial overlap
Not stated.

## Main results
- Latent action spaces show clusters aligned with true actions in BigFish, Chaser, Dodgeball, Maze, Miner, Plunder and StarPilot; more fragmented in Climber, CoinRun, FruitBot, Jumper, Ninja (Sec. 6.3, Fig. 5).
- Online decoding: "we are able to fully recover expert performance within only 4M frames, while PPO from scratch reaches only 44% of expert performance"; exceeds the expert in 9 of 16 tasks (Sec. 6.1, Fig. 3).
- Offline decoding with a few hundred labelled transitions matches 4M-step PPO, but "performance eventually plateaus below the level of online decoder training" because the decoder sees no state (Sec. 6.2).
- Removing VQ lowers online performance though FDM loss is lower (App. A.2). The baseline ILPO collapses on the full Procgen distribution (Sec. 6.1, App. A.5).

## Points that bear on the project
- Latent actions are learned with no labels, but mapping them to real actions needs labelled pairs: "a latent → true action decoder can be learned in a supervised manner" (Sec. 4.3), with about 200-256 pairs.
- The paper does not state or test any identifiability result for latent actions. It says only that the latent space "closely corresponds" to the true one: "highly interpretable and closely corresponds to the true action space" (Fig. 1 caption).
- Duplicated latent clusters per true action (four per action in BigFish) are described as a state-dependence effect, not as a symmetry: "likely reflecting how taking the same true action in different parts of the state-space can have differing effects" (Sec. 6.3).
- Ambiguity is attributed to partial observability and stochasticity: "making it ambiguous which parts of an environment transition are due to the agent and which are due to stochastic effects or unobserved information" (Sec. 5).
- Ground truth is available because data come from a synthetic expert: "allows us to better evaluate our method, as we can directly access the expert policy's true actions" (Sec. 5).

## Could not determine
- Figures (UMAP plots) were not viewed, so cluster quality is taken from the text and captions.
- Whether any actions in Procgen are interchangeable, or whether the paper checked for relabelling ambiguity: not stated.
- The hyperparameter table values were not captured by the text conversion beyond the caption.
