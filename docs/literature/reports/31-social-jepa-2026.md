# Source 31: Social-JEPA, emergent geometric isomorphism (withdrawn; full text not read)

- **Read:** The arXiv abstract pages only (https://arxiv.org/abs/2603.02263 and the v1 abstract page). The full text could not be read: the HTML (arxiv.org/html/2603.02263) and PDF (arxiv.org/pdf/2603.02263 and the v1 PDF) all returned HTTP 404. The paper has been withdrawn, so no PDF is available. Everything below comes from the abstract page, through a summarising fetch tool that paraphrased the abstract. Only the quoted fragments are verbatim.
- **Version:** v1 28 Feb 2026, v2 17 Apr 2026, v3 29 Aug 2026; all three are withdrawn. The page's title is "Social-JEPA: Emergent Geometric Isomorphism" (not the longer title given in the task). Listed author: Youjin Wang. Comments field: "arXiv admin note: This submission has been withdrawn by arXiv administrators due to incorrect authorship." and "Author list truncated".

## What it does
Per the abstract (paraphrased), separate agents build predictive (JEPA-style) world models from different viewpoints of the same environment, with no parameter sharing or coordination. The claim is that their latent spaces end up related by an "approximate linear isometry", which allows translation between them. It is also claimed that this holds despite large viewpoint shifts and little raw-pixel overlap. A classifier trained by one agent is said to work for the other without extra gradient steps. Method details were not available.

## Data and pairing
- Modalities or data sources aligned: Different viewpoints of the same environment. The modality is presumably visual ("raw-pixel overlap", "decentralized vision systems"); this is inferred from the abstract wording, not confirmed from the text.
- Are the models trained on the same data, on different data from the same source, or on different modalities? Per the abstract, different viewpoints of the same environment, so it appears to be one modality (visual) and one environment. Whether the two agents see matched moments is not stated.
- **Is any paired data used:** Not stated. The abstract says agents learn "without shared parameters or coordination", but that concerns training, not how the linear map is fitted. Whether the map is fitted from matched observations of the same states could not be settled, because the method section was not accessible. The task's key open question stays unresolved.
- Is there a known ground truth for the alignment, and how is it scored? Not stated. The abstract mentions classifier transfer without extra gradient steps, which suggests a downstream accuracy score; this is not confirmed.

## Symmetries and errors
- Does it discuss symmetries, isometries, automorphisms, or ambiguities that alignment can't resolve? The abstract mentions an "approximate linear isometry" between latent spaces. Nothing further is stated.
- **Does it predict, in advance, which items will be confused?** Not stated.
- Does it measure which items get confused, and relate that to any property of the data? Not stated.
- Anything resembling near-symmetries, graded confusion, or breaking a symmetry? Not stated.

## Partial overlap
- Not stated. The abstract mentions "little raw-pixel overlap" between viewpoints, which is overlap in pixels, not different sets of things in the two worlds.

## Main results
Only abstract-level claims (paraphrased): approximate linear isometry between latent spaces; the alignment holds under large viewpoint shifts; classifier transfer without gradient steps; distillation-style transfer speeds later learning and cuts total compute. No numbers were available.

## Points that bear on the project
- The paper is withdrawn by arXiv administrators "due to incorrect authorship", with all three versions withdrawn.
- It concerns separate agents viewing the same environment from different viewpoints (abstract), so the setup appears to be a single environment and a single modality, not language versus video.
- The abstract says the latent spaces are related by an "approximate linear isometry"; whether that map is fitted with or without paired data is not available.

## Could not determine
- Whether the linear map is fitted without paired data (for example without matched observations of the same states). This is the key open question and the text was not accessible.
- Whether the two models see the same environment or different ones: the abstract says the same environment from different viewpoints. Whether they share a modality is not stated, though it appears visual.
- Scoring, ground truth, symmetries, partial overlap, and all quantitative results.
- A usable full text may exist only from the code link on the arXiv page, which was not followed.
