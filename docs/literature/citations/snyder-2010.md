# Citation check: Snyder, Barzilay & Knight (2010)

- **Read:** full text of the ACL 2010 paper (pp. 1048-1057), downloaded as PDF from the ACL Anthology and converted with pdftotext. Everything cited below was read directly. Table 1's cell values came out garbled in the text conversion, so the figures quoted are from the prose.
- **Link checked:** https://aclanthology.org/P10-1107.pdf works. Title, authors, venue and year (ACL 2010, Uppsala) match the citation.

## Claims

### 1. "Statistical decipherment and grounded language learning (Knight et al., 2006; Snyder, Barzilay & Knight, 2010; ...)": "Ciphers, lost scripts and foreign text can be read by fitting a model of the hidden source; sentences can be matched to records of the world they describe"
- **Verdict:** Supported with a caveat. The paper reads a lost script, Ugaritic, by fitting a generative model. But it depends on a known, related language and on substantial hand-built resources, so it is not a no-supervision case.
- **Evidence:**
  - Task and result: "Given a non-parallel corpus in a known related language, our model produces both alphabetic mappings and translations of words into their corresponding cognates... the model correctly maps 29 of 30 letters to their Hebrew counterparts, and deduces the correct Hebrew cognate for 60% of the Ugaritic words which have cognates in Hebrew." (Abstract)
  - Fitting a model of a hidden source: "This model assumes that each word in the lost language is composed of morphemes which were generated with latent counterparts in the known language." (Section 1)
  - **What is assumed known:**
    - A related language, with a non-parallel corpus: "As our known language corpus, we use the Hebrew Bible, which is both geographically and temporally close to Ugaritic." (Section 7)
    - A hand-annotated Hebrew lexicon: "To extract a Hebrew morphological lexicon we assume the existence of manual morphological and part-of-speech annotations (Groves and Lowery, 2006)." (Section 7)
    - Hebrew affixes: "we assume that the inventory and frequencies of prefixes and suffixes in the known language are given." (Section 4)
    - Hand-set character-mapping priors, which use knowledge of the answer's shape: "reflecting the knowledge that there are eight more Ugaritic than Hebrew letters." (footnote 2, Section 5). The model also disallows Ugaritic deletions and allows one Hebrew insertion per morpheme, with probability 0.4 (Section 5).
    - Sparsity is an assumed property: "We assume that an accurate alphabetic mapping between related languages will be sparse." (Section 1)
    - The sampler is initialised from the earlier cipher method: "We initialize our model with the results of the HMM-based baseline (see section 8), and rule out character substitutions with probability < 0.05 according to the baseline." (Section 6)
    - Assumptions about the lost script: alphabetic, transcribed, with words separated, and each word a stem with optional prefix and suffix (Section 4).
  - **Seed pairs:** none are used. The paper contrasts itself with lexicon induction that relies on "a seed lexicon, and cognate information" (Section 2). The cognate and character knowledge instead comes through the related-language lexicon and the hand-set priors above.
  - **Scoring:** against gold annotation made by the authors. "we annotated the words in the Ugaritic lexicon with the corresponding Hebrew cognates found in the standard reference dictionary" (Section 8), giving "Hebrew cognates for 2,155 word forms, covering almost 1/3 of the Ugaritic vocabulary". The scores are:
    - Alphabet mapping: "we simply count the number of Ugaritic letters that are correctly mapped to one of their Hebrew reflexes", against "the well-established relationship between the Ugaritic and Hebrew alphabets". The model gets 29/30 (96.67%) and the baseline 22/30.
    - Translation: accuracy on distinct word-forms (type level) and by frequency (token level), over only the words that have Hebrew cognates, plus morpheme-level accuracy and mean Levenshtein distance to the true cognate (0.52 for the model, 1.26 for the baseline).
    - Cognate identification: an ROC curve (Figure 2).
    - Morphological segmentation: precision, recall and F-measure (Table 2).
    - Translation of "over 60% of all distinct Ugaritic word-forms with Hebrew cognates and over 71% of the individual morphemes" (Section 8). The abstract and introduction give 60.4% and say the baseline translates 29%.
  - Scope limit: "many words can only be deciphered by examining their literary context. Our model currently operates purely on the vocabulary level" (Section 9). It uses no context or co-occurrence of words.
- **Suggested wording:** "Ciphers, lost scripts and foreign text can be read by fitting a model of the hidden source (for example, Ugaritic read through Hebrew with a model of how related words change; the known related language and its annotated lexicon are given); sentences can be matched to records of the world they describe". If the cell must stay short, add "given a known related language" after "lost scripts". Avoid implying the method works with no known counterpart language or no prior knowledge.

## Anything else the proposal should know
- The paper's own baseline is the Knight et al. (2006) cipher method, so the two citations in the row are linked, and the paper says the earlier method "had not been applied to archaeological data" (Section 2). The Ugaritic result is therefore the first use of such methods on a lost language, not a separate kind of method.
- The paper states why it differs from distributional alignment: "distributional methods that rely on co-occurrence analysis operate over large corpora, which are typically unavailable for a lost language" (Section 2). Its input is word lists and character edits, not co-occurrence, so it is evidence for reading a script via a related language and says nothing on aligning two streams that share a world. The sentence-to-record-of-the-world half of the table cell is not covered by this paper.
- The Ugaritic scores come from a language pair with a large shared vocabulary of true cognates (the words with cognates are about a third of the vocabulary) and with gold annotation built by the authors. They are not a generic measure of lost-script decipherment.
