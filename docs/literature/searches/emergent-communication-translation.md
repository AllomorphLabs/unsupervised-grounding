# Search: translating emergent communication without paired data

## How searched

- Web searches (standard and one extended) on: unsupervised translation of emergent communication; Goldwasser/Belinkov follow-ups; unsupervised translation and decipherment of animal communication; partial overlap of concepts in emergent-language translation; "Translating Neuralese"; Carmeli et al. 2024.
- Citation trail: Semantic Scholar's citations endpoint for arXiv 2502.07552 returned five citing items (2026 or undated: "Portable Semantics, Private Dialects", "EmCom-Diffusion", "Verifiable Semantics for Agent-to-Agent Communication", "Toward Test-Time Adaptation for Emergent Language Under Complexity Shifts", "Proposal: Deciphering Electrocommunication with MARL and Unsupervised Machine Translation"). Screened by title only; none looked like unpaired translation. The API then returned HTTP 429, so the Goldwasser et al. citation list and title searches could not be run. This trail is therefore thin.
- Also followed the reference list of Levy et al. (2025) to Andreas et al. (2017), Yao et al. (2022) and Carmeli et al. (2024).
- Raw PDFs downloaded with curl into a fresh folder and converted with `pdftotext` (untrusted data, script kept elsewhere). Quotes below are from that raw text.

## Candidates read

### 1. Lee, Cho, Weston & Kiela (2018), "Emergent Translation in Multi-Agent Communication", ICLR 2018, arXiv 1710.06922v2. Read: full text and appendices A-F.
- **Setting:** translation between natural languages (English/German/Japanese), not an emergent language. Two agents, each speaking a different language, play an image-referential game.
- **Pairing and pretraining:** no sentence pairs, but images are the shared anchor and each language's captions are paired with its own images. "we partition the images in the training set into two parts (one for each langauge) and only use captions in one language for each half and not the other." Some variants initialise with pretrained image-captioning models ("pretrained, spk & enc fixed"); image features come from a pretrained ResNet-50.
- **Scoring:** BLEU against ground-truth translations (known meanings).
- **Overlap or richness:** the two languages see disjoint image sets (same domain). Non-concrete domain: "most words in the source sentence from WMT'15 do not occur in Multi30k's training set, hence our model mostly receives <UNK> vectors", and it "generally produces poor quality translations" (App. E). A multilingual community learned "better and faster" than a bilingual pair (abstract).
- **Confusions:** no analysis of which meanings are confused.
- **Key quote:** "our translation system fails without a common visual modality (see Appendix D)."

### 2. Andreas, Dragan & Klein (2017), "Translating Neuralese", ACL 2017, arXiv 1704.06960v5. Read: full text and appendices.
- **Setting:** interpret messages of learned deep communicating agents by translating them to natural language.
- **Pairing and pretraining:** "Unlike in typical machine translation problems, we have no parallel data to learn from." Instead, it uses interaction data from both agents and humans in the same game, with the aim of matching the beliefs a message induces. Human gameplay was collected (about 400 driving games from Mechanical Turk). A bilinear feature model pretrained for classification is used for the birds task input.
- **Scoring:** belief evaluation and behaviour evaluation (listener accuracy, reward, completion rate) in reference and driving games; translation tables are scored through a "model human" that matches real human judgments "83% of the time".
- **Overlap or richness:** a worked example of two languages with different resolution: "The top language (in blue) has a unique name for every kind of shape, while the bottom language (in red) only distinguishes between shapes with few sides and shapes with many sides." Translating "hexagon" into the coarser language is lossy under a semantic criterion. Only an illustration, with no experiment on degree of overlap.
- **Confusions:** not analysed per item. The driving game is reported as harder: "Driving states are challenging to identify based on messages alone."

### 3. Yao, Yu, Zhang, Narasimhan, Tenenbaum & Gan (2022), "Linking Emergent and Natural Languages via Corpus Transfer", ICLR 2022, arXiv 2203.13344v1. Read: full text (main body, Sections 4-5, appendix A).
- **Setting:** pretrain on emergent-language corpora to help natural-language tasks; proposes a translation score as an evaluation metric for emergent languages.
- **Pairing and pretraining:** paired data is used for the translation metric: "we use a small set of captioned images ... and train a translation model to map emergent sentences to natural sentences". Image features come from a pretrained ResNet-18. So this is supervised, not unpaired.
- **Scoring:** ROUGE-L of the translation, correlated with downstream perplexity (Pearson 0.83 for Hebrew, versus 0.74 for game accuracy and 0.003 for topographic similarity).
- **Overlap or richness:** the game setups vary vocabulary and sequence length ((V, T) in {(4035, 5), ...}). No study of partial overlap.
- **Confusions:** not studied.
- **Key quote:** "a higher translation score means the emergent and natural sentences are closer in structure and semantics, similar to how French-English translation might be easier than Chinese-English."

### 4. Carmeli, Belinkov & Meir (2024), "Concept-Best-Matching: Evaluating Compositionality in Emergent Communication", ACL Findings 2024, arXiv 2403.14705v1. Read: full text and appendices.
- **Setting:** maps emergent words to natural-language concepts by a best-match (Hungarian algorithm) over word-concept co-occurrence counts.
- **Pairing and pretraining:** needs gold labels at evaluation: "Our analysis is limited to datasets where gold label phrases exist." The agents need no labels in training. The matching is a co-occurrence count between sender words and the gold labelling rule for the same object, so it is paired at evaluation. Agents are trained from scratch (SHAPE, THING games).
- **Scoring:** CBM score in [0, 1] plus counts of ambiguities, paraphrases and unmatched concepts.
- **Overlap or richness:** channel capacity versus concept count is varied: "GS communication suffers from a high rate of unmatched concepts (up to 0.5) ... low # of unique words (18) compared to # of unique concepts (50)". Closest thing to a mismatch in how many things each side can express.
- **Confusions:** yes, categorised, not related to a symmetry: "Ambiguities happen when the same EC word is mapped to different concepts ... Paraphrases are EC words that do not have a best-matched concept node ... Unmatched concepts have no matching EC word."

### 5. Pickett, Nain, Modayil & Jones (2024), "The Ungrounded Alignment Problem", arXiv 2408.04242v1. Read: full text and appendices.
- **Setting:** an encoder is trained from scratch on a stream of images of characters (permuted EMNIST, or CIFAR classes standing for letters) to recover which letter each image is, without labels.
- **Pairing and pretraining:** no labels at any point: "at no point is our learner given labeled images". It does use a fixed, counted English bigram table: "we provide our model with hard-coded knowledge of the bigram distribution for characters in English text", counted from the same Wikipedia text used to produce the image stream. So both sides share one world and one corpus, rather than two independently generated streams.
- **Scoring:** known ground truth (letter classes): trigger-word detection accuracy and single-character accuracy, 82.14% (EMNIST), 23.08% (CIFAR26), against 3.85% chance; an oracle trained with labels is the comparison.
- **Symmetry and confusion:** states an ambiguity directly: "there is nothing to break the symmetry between l and h, which have nearly identical priors (prob ≈ 0.036725)". Unigram-only losses fail. It also reports that characters are learned roughly in order of frequency (e, a, t first).
- **Overlap or richness:** not studied. Future work: "It would also be interesting to see how robust this approach is to domain shift." The bigram table and the training text are both from English Wikipedia.

### 6. Andreas et al. (2021), "Cetacean Translation Initiative: a roadmap to deciphering the communication of sperm whales", arXiv 2104.08614v1. Read: full text.
- A roadmap, with no alignment method or experiment. It lists "unsupervised translation (79, 91)" among advances for human languages (citing Lample et al. and Artetxe et al.), and says whale meaning will be approached through "the grounding of minimal units ('morphemes')" with behavioural context. It states that "Currently existing whale bioacoustic datasets are likely too small for this purpose".
- Pairing, scoring, overlap and confusions: not applicable.

## Screened out

- Kouwenhoven et al. (2024), arXiv 2407.17960 (opened, abstract and introduction only): inter-agent representational alignment inside one game, not translation; uses pretrained DinoV2.
- Paradise et al. (2025), WhAM, arXiv 2512.02206: read the abstract and body. It fine-tunes a music-pretrained model (VampNet) on whale codas and says "translation is in the acoustic sense; semantic translation remains a distinct and more ambitious goal."
- Beguš et al. (2023), "Approaching an unknown communication system by latent space exploration", arXiv 2303.10931: seen in search results only (title and snippet); latent-space probing, not translation.
- Dolph2Vec (2606.12503), BioLingual (2308.04978; uses paired audio-text captions), "No Free Lunch from Audio Pretraining" (2508.10230): seen in search results only; no unpaired translation.
- Citing papers listed under "How searched": titles only, not opened.

## Not accessible

- Semantic Scholar's citation list for Goldwasser et al. (2023): not retrieved (HTTP 429).
- Emergent Communication Pretraining for Few-Shot Machine Translation (Li et al., 2020): known only from Yao et al.'s reference list; not opened.
- No paper on translating animal communication to human language without parallel data was found beyond the theory and roadmap already known.

## Bearing on H4

- None of the six papers varies how much two sides overlap, and none reports accuracy as a function of overlap.
- Lee et al. (2018): both sides' languages are anchored to the same images, but with disjoint image sets; words absent from the training set map to `<UNK>` and give poor translations (App. E).
- Andreas et al. (2017): gives a one-sentence example of a language with a coarser vocabulary than the other (three shapes versus "few sides"/"many sides"), with no measurement of it.
- Carmeli et al. (2024): measures the share of concepts with no matching word ("Unmatched", up to 0.5) as a function of channel size, but against gold labels, not by comparing two learned systems.
- Levy et al. (2025) (seed): no per-paper result extracted here beyond its search summary, which says games with more semantic diversity were more translatable.
- Pickett et al. (2024): the unpaired mapping succeeds on a full 26-letter alphabet shared by both sides, and the authors flag domain shift and other languages as untested.
- For H3-style confusion structure: Pickett et al. name a specific symmetry-like confusion (l versus h, near-equal frequency) after the fact. No paper in this set predicts confusions in advance or links them to a world's symmetries.
