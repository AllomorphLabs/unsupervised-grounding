# Novelty sweep: controlled or synthetic worlds for grounding, world models and cross-modal alignment

Searched 30 Nov 2026. Quotes are verbatim from raw PDF text extracted with pypdf (downloaded from arxiv.org/pdf/<id>, converted by a script run with `python -I`). Page numbers are not given; locations are by section or figure where the extracted text shows them.

## How searched

- Web search (about six queries, standard and extended) on: text and grid/video renderings of one world; models trained from scratch on synthetic worlds then aligned; unpaired cross-modal alignment; Platonic representation with controlled worlds; text-only vs vision-only on grid worlds; symmetry and confusion.
- Semantic Scholar citation lists for Li et al. 2023 (2210.13382) and Vafa et al. 2024 (2406.03689), screened by title (about 200 titles). Citing papers were mostly probing studies of single models (OthelloGPT rule violations, TaxiGPT, grid-world LLM benchmarks, world-model physics probes). None had two separately trained models on two renderings of one world.
- arXiv API keyword queries returned noise (query syntax problem), so they were not relied on.
- One result (a GitHub page for this project itself) was ignored.

## Candidates read

### 1. Schnaus et al., "Shared Geometry As A Rosetta Stone: Cross-Modal Alignment Without Paired Data", arXiv 2610.09411 (2026)
- **Read:** full text including appendices, via PDF text.
- **Controlled world with ground truth:** No. Natural datasets (MS COCO, others across seven scientific domains). Scoring is by held-out label or paired-index agreement.
- **Two models on two renderings:** Yes, independently trained unimodal encoders, but pretrained ones, on real data.
- **Paired data:** None for the main method: "It uses no paired examples, class labels, or shared reference points." Training sets are split so no correspondence exists: "We draw one random permutation of the corpus, give the first half to one modality and the second half to the other." A few-pair regime is studied separately.
- **Predicts confusions:** No. It reports confusions afterwards: "The four cell lines of SNARE-seq separate, but BJ and K562 are matched to each other, so the matrix is diagonal up to that swap." It also says "Currently, we cannot reliably determine from unpaired data alone whether two spaces are sufficiently similar to be aligned." Success is predicted only by embedding-geometry similarity (CKA).
- **Closest point:** unpaired alignment of independently trained models of different modalities, with a coarse-versus-fine result: "The recovered alignment is often substantially better at matching coarse semantic structure than fine-grained details."

### 2. Balestriero & LeCun, "Proving and Improving the Platonic Representation Hypothesis with JEPAs", arXiv 2610.39302 (2026)
- **Read:** full text (about 27k words extracted); read the abstract, introduction, synthetic-world figures and the unpaired-benchmark claim closely; the rest skimmed by search.
- **Controlled world with ground truth:** Partly. The theory is stated for a world z with two kinds of view, and there is a small "synthetic world of five classes of six states" (Figs 4, 12), scored by canonical correlation "over paired observations". The main experiments use web captions and images.
- **Two models on two renderings:** Yes, image JEPA and text JEPA trained separately; real experiments use frozen or trained encoders on web data.
- **Paired data:** Theory requires each model's positive pairs to be two views of one scene, not cross-modal pairs. The captioner uses a linear map "the only part fitted on pairs"; the pair-free result "aligns a vision and a language encoder from unpaired images and captions" (benchmark of Schnaus et al.).
- **Predicts confusions:** Not stated. The theorem is "the same representation up to one rotation"; bad views give "misalignment ... bounded otherwise".
- **Closest point:** a proof that separately trained models of different modalities agree up to a single rotation when positives are good views of one world state: "JEPAs trained separately on any number of modalities learn the same representation up to one rotation whenever their positive pairs are two observations of one scene". The title figure shows a world with "A red sphere next to a blue cone."

### 3. Li et al., "Platonic Representation Hypothesis on World Models", arXiv 2608.23720 (2026)
- **Read:** full text.
- **Controlled world with ground truth:** Simulated control tasks (PointMaze, Wall and others, five in total); scored by planning success, not by entity-level ground truth.
- **Two models on two renderings:** Different frozen visual encoders (DINOv2, SigLIP, MAE) feeding world models of the same environment. Same modality (images); no text.
- **Paired data:** Stitching uses "lightweight MLP adapters between frozen components", trained on the same environment data. Unpaired alignment not tested.
- **Predicts confusions:** No. Stitching direction is discussed: "Pairs of strong planners ... tend to exhibit near-symmetric recovery, supporting functional interchangeability".
- **Closest point:** separately trained world models of one environment, mapped onto each other. Limitation as stated: "Our conclusions are limited to frozen-encoder DINO-WM models and five simulated control tasks."

### 4. "Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale", arXiv 2604.18572 (2026) (authors not recorded)
- **Read:** full text; focused on abstract, discussion and appendix D.
- **Controlled world:** No. Real image-text data with synthetic captions.
- **Two models on two renderings:** Yes (pretrained vision and language models), measured with mutual k-NN on given pairs.
- **Paired data:** Pairs are used to measure alignment.
- **Predicts confusions:** No.
- **Closest point:** "the one-to-one text-image pairing favors alignment, while alignment decreases with non-bijective data" and "neither stronger language models nor richer captions yield fine-grained alignment". Relevant only as a measured effect of mismatched correspondence between the two sides.

### 5. "Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models", arXiv 2510.08492 (ICLR 2026)
- **Read:** full text; framing and training sections.
- **Controlled world:** No; real image/text data. A "shared ground-truth reality" is posited in theory only: "as long as each modality samples from the same underlying ground-truth latent space, it may be sufficient to align their marginal distributions".
- **Two models on two renderings:** One model trained with unpaired data from another modality; not two separate models aligned afterwards.
- **Paired data:** Unpaired by design.
- **Predicts confusions:** No.
- **Closest point:** theoretical statement that unpaired data from a second modality helps estimate a shared latent world.

## Screened out (title and abstract only)

- 2609.21748 World Modeling in Transformers (TaxiGPT): one model, probing of a map; no second stream.
- 2610.37588 Understanding the limits of latent world models: equivariance between environment transitions and latent dynamics for one model; no cross-modal alignment.
- 2611.29715 From States to Dynamics: Detecting Rule Violations in OthelloGPT: single model.
- 2608.15809 Operation-level causal transfer across finite isomorphic symbolic domains: pretrained Qwen, interventions across isomorphic domains, not unpaired alignment of separately trained models.
- 2609.33347 MultiEcho, 2611.27149 Where Structure Enters a World Model, 2610.22312 Grid-Bench, 2610.18637 Grid or Nodes: single-model evaluations of world models.
- 2610.31066 Dual Exam: abstract describes benchmark of agents and world models; extracted text unusable (see below).
- 2510.02425 Words That Make Language Models Perceive: pretrained text LLMs against vision encoders.
- 2507.01201 JAM: aligns frozen pretrained models with paired training.
- 2509.15915 Foundation Models as World Models (text grid worlds): states it studies pretrained models zero-shot.
- 2609.13879 Map Users and Mapmakers: philosophical framework.

## Not accessible

- 2610.31066 Dual Exam: PDF downloaded but the extracted text was unrelated brand-guideline material, so only the arXiv abstract was read; not reported as a candidate.
- "Word embeddings from text corpora: A simulation study on the representation of underlying structures" (appears in citations of Li et al. 2023, no arXiv id): web search did not locate it; not read.
- No paper was found, in this sweep, in which two models are trained from scratch on two renderings of one controlled world and aligned without pairs, or that registers in advance which entities will be confused; absence in this search is not a claim about the literature as a whole.
