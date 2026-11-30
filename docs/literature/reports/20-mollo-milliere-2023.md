# Source 20: Mollo & Millière, "The Vector Grounding Problem"

- **Read:** full text of the arXiv HTML version (sections 1-8; references skimmed only for a keyword search). No appendices exist.
- **Version:** arXiv 2304.01481v3, 9 Dec 2025 ("Forthcoming in Philosophy and the Mind Sciences").

## What it does
A philosophy paper. It asks whether LLMs, trained on text alone, can have internal states and outputs that are about extra-linguistic reality "independently of the meaning human interpreters project onto them" (abstract). It separates five notions of grounding, argues that only referential grounding matters, and takes from teleosemantic theories two conditions for it: causal-informational relations and a history of selection. It argues that LLMs can meet both conditions, mainly through preference tuning, and more tentatively through pre-training in formally constrained domains and through in-context learning. There are no experiments or models of its own.

## Data and pairing
- Modalities or data sources aligned: not applicable. The paper discusses text-only LLMs, CLIP, frozen-LLM vision-language models, SayCan and robot VLA models.
- Same data, different data or different modalities? Not applicable.
- **Is any paired data used?** Not applicable (no method). Of CLIP it says: "CLIP receives batches of image-text pairs and learns to maximise the similarity between embeddings of matched pairs" (7.3). That is a description of someone else's model.
- Ground truth for alignment: not applicable. The pairing questions do not apply to a philosophy paper.

## Symmetries and errors
- Symmetries, isometries or automorphisms: not stated. A keyword search for symmetry, isomorphism and permutation found no use in the text. The nearest point is on structural mappings: "Such mappings are cheap: they can be found between any two sets with the same cardinality" (6.2.2).
- **Predicts in advance which items will be confused?** No.
- Measures which items get confused? No.
- Near-symmetries, graded confusion, breaking a symmetry: not stated.

## Partial overlap
Not stated.

## Main results
- Five notions of grounding (4, Fig. 1): referential (representation to worldly referent), sensorimotor (word to sensory representation, or transducer contact), relational (word to other words), communicative (common ground between speakers) and epistemic (expression to a knowledge base). The authors "contend that only one of these five notions of grounding is crucial": referential (4).
- Sensorimotor grounding is rejected as sufficient. The representation view "merely postpones the crucial question: how do sensorimotor representations themselves establish contact with the world?" (4.6). Relational grounding "merely spins the wheels on the representational merry-go-round" for terms that refer to the world (4.6), though it may suffice for logical connectives and syntax.
- Two conditions for referential grounding (5, 6): "internal representations are states that carry information about the world, have the selected function to do so, and are appropriately used by the system in virtue of the information they carry" (5).
- Text-only LLMs meet the causal condition indirectly: "LLMs stand in no direct causal connection to worldly entities, but they do stand in indirect ones, mediated by the humans who generated the training data" (6.1).
- Selection history: strongest for preference tuning (6.2.1). For pre-training alone the claim is limited: it "may" give world-involving functions "at least in some limited, formally constrained domains", with Othello-GPT as the example (6.2.2). The authors call this "plausible, though speculative".
- Multimodality and embodiment are "neither necessary nor sufficient for referential grounding" (7.3; 8). CLIP "fails to achieve referential grounding" because its contrastive objective sets "no clear normative standard for success beyond the matching task itself" (7.3).

## Points that bear on the project
- Structural correspondence is explicitly not enough for grounding: "standing in mapping relations to states of the world—also known as 'structural resemblance'—is insufficient for representation" (6.2.2). A matching of two models' representations is such a mapping. The paper adds that the states must have "the function of representing those worldly domains and be used by the system to generate outputs precisely because they have this representational function" (6.2.2).
- Its condition for grounding in a world that is not physical: "The relevant world need not be our shared, physical world, but can encompass other extra-linguistic domains, such as the 'game world' of chess rules, pieces, and moves" (6.2, footnote 23). It also says domains with "explicit, formalised rules" and "a fixed ontology" are where pre-training alone is most plausible (6.2.2).
- Pairing of a text model with a perceiving model is judged by selection history, not by sensory contact. For the frozen-LLM-plus-vision-encoder case: "The addition of a superficial mapping to the embedding space of a visual encoder provides a form of sensorimotor grounding, but it does not contribute to the referential grounding inherited from the pre-trained LLM" (7.3). A learned connection between a language model and a perceiving model is called sensorimotor grounding, not referential.
- On common ground between speakers: "the same linguistic expressions may be referentially grounded in different ways for different speakers" (4.4). That is stated about speakers, not about two models.
- The text does not say whether aligning two separately trained models without paired data would count as grounding. It also does not discuss unpaired alignment at all.

## Could not determine
- Whether the authors would count unpaired alignment between a text model and a perceiving model as grounding: not addressed in the text.
- Which selection process the authors would attribute to an alignment objective: not stated.
- Reference-list entries were not read in detail.
