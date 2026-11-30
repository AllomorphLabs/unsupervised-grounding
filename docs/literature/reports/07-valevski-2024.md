# Source 7: GameNGen, diffusion models as real-time game engines

- **Read:** Full arXiv HTML text, main body and Appendices A.1-A.10. Figures and tables were not visible. The HTML conversion dropped inline maths, so the PSNR, LPIPS and FVD values in the results text and Tables 1-3 were not readable. Only the abstract's PSNR of 29.4 and the appendix A.7 PSNR figures could be read.
- **Version:** arXiv 2408.14837v2, 24 Apr 2025 (ICLR 2025).

## What it does
GameNGen asks whether a neural model can simulate a complex video game (DOOM) interactively, in real time, at quality comparable to the original. An RL agent first plays the game and its play is recorded. A diffusion model, fine-tuned from Stable Diffusion v1.4, is then trained to predict the next frame from past frames and actions. Noise added to the context frames during training limits auto-regressive drift. It is evaluated by next-frame PSNR/LPIPS, FVD over short rollouts, and human raters.

## Data and pairing
- Modalities or data sources aligned: not an alignment paper. The model maps (past frames, past actions) to the next frame. Pixels and key-press actions are the only modalities. No text or language.
- Training data: the model is trained on the RL agent's recorded play, not the same data as anything else: "The entirety of the agent's actions and observations corpus during training is maintained and becomes the training dataset for the generative model in a second stage." (Sec. 3). This includes untrained, random-policy play (Sec. 3.1). Training uses "a random subset of 70M examples" (Sec. 4.2).
- **Is any paired data used:** yes, but of a different kind from the project's. Frame-action pairs are used throughout: "We condition the model on trajectories, i.e. on a sequence of previous actions and observations (frames) and remove all text conditioning." (Sec. 3.2). Each action is embedded and replaces the text cross-attention. No cross-model alignment is performed.
- Pretrained weights are used: "We re-purpose a pre-trained text-to-image diffusion model, Stable Diffusion v1.4" (Sec. 3.2).
- Ground truth: the real game, scored in two ways. One is teacher-forced next-frame PSNR/LPIPS against the true frame. The other is rollout FVD against ground-truth trajectories, plus human raters (Sec. 5.1).

## Symmetries and errors
- Symmetries, automorphisms or unresolvable ambiguities: not stated.
- **Predicts in advance which items will be confused:** no.
- Measures which items get confused: not stated. Errors are described qualitatively. "the model likely learns strong heuristics... if the player repeatedly shoots, GameNGen might decide to spawn an enemy, as the agent would usually shoot when enemies are present." (Sec. 7)
- Near-symmetries, graded confusion, or breaking a symmetry: not stated.

## Partial overlap
- Not stated. The nearest content is the out-of-distribution test (A.4), where frames are edited so that characters or structures from other levels appear, and the model "often consistently integrates the added characters into the new location". This is not a study of mismatched sets of things between two models.

## Main results
- Abstract: "GameNGen runs at 20 frames per second on a single TPU"; "Next frame prediction achieves a PSNR of 29.4, comparable to lossy JPEG compression."
- Human raters (Sec. 5.1): they chose the real game over the simulation "58% or 60% of the time" for 1.6 s and 3.2 s clips, and 50% for clips taken after 5 to 10 minutes of auto-regressive play. The authors "could often identify the real game after just a few seconds of play."
- Agent data against random-policy data (Sec. 5.2.3): single-frame PSNR 25.06 against 24.42. After 3 s of auto-regressive generation, 19.02 against 16.84. "training the model on random trajectories works surprisingly well, but is limited by the exploration ability of the random policy."
- Context length (Sec. 5.2.1): quality improves with context, then reaches an asymptote.
- Dataset size (A.3): the 1M-example model "can render novel viewpoints well but struggles with consistency and game logic (it cannot kill monsters)".

## Points that bear on the project
- Failure mode, auto-regressive drift: "The domain shift between training with teacher-forcing and auto-regressive sampling leads to error accumulation and fast degradation in sample quality" (Sec. 3.2.1). Fig. 4 shows a static trajectory in which "Quality degrades fast after 20-30 steps." Without noise augmentation, "quality degrades quickly after 10-20 frames" (Fig. 7).
- Failure mode, state tracking over time: "GameNGen suffers from a limited amount of memory. The model only has access to a little over 3 seconds of history" (Sec. 7). Game state is carried partly through the screen, "some of the game state is persisted through screen pixels (e.g. ammo and health tallies...)". "it's easy to create situations where this context length is not enough".
- Increasing context beyond 64 frames brought only marginal gains, though "much of the game state is persisted for much longer periods" (Sec. 5.2.1, 7). Fidelity of hidden state is not measured directly. It is judged by image metrics and human raters.
- Evaluation is pixel-level and perceptual: teacher-forced PSNR/LPIPS, rollout FVD, and human raters (Sec. 5.1). Per-frame metrics are noted as limited once rollouts diverge: "the predicted and ground-truth trajectories often diverge after a few steps... per-frame metrics are limited in their ability to capture this".
- Coverage of the training data limits fidelity: "our agent, even at the end of training, still does not explore all of the game's locations and interactions, leading to erroneous behavior in those cases" (Sec. 7).

## Could not determine
- The numeric PSNR, LPIPS and FVD values in Sec. 5.1 and Tables 1-3, which the HTML conversion dropped.
- Anything shown only in figures (Figs. 4-11, 13-16) or in the supplementary videos.
