# Citation check: Søgaard, Ruder & Vulić (2018)

- **Read:** the full ACL Anthology PDF (all 9 pages plus references), converted to text with pdftotext. The correlation symbol in the extracted text is garbled (it reads "(  0.89)"; the Figure 4 caption has "( = 0.89)"), so I can't confirm from the text which correlation coefficient it is.
- **Link checked:** https://aclanthology.org/P18-1072.pdf works. Title: "On the Limitations of Unsupervised Bilingual Dictionary Induction", ACL 2018, pp. 778-788.

## Claims

### 1. "Unsupervised translation (...; Søgaard, Ruder & Vulić, 2018)": "Works when spaces are near-isomorphic; fails when they are not"
- **Verdict:** Supported with a caveat
- **Evidence:**
  - Failure under differing conditions: "unsupervised bilingual dictionary induction performs much worse on morphologically rich languages that are not dependent marking, when monolingual corpora from different domains or different embedding algorithms are used." (Abstract)
  - Isomorphism is not directly measured as a pass/fail test for the failing cases. The paper shows embedding spaces are generally not isomorphic: "We take this as evidence that word embeddings are not approximately isomorphic across languages." (Section 2) Even for English-Spanish, "only in 1/10 of the samples were the corresponding nearest neighbor graphs isomorphic." (Section 2)
  - The measure is a spectral one: "we introduce a spectral metric based on Laplacian eigenvalues (Shigehalli and Shettar, 2011) that quantifies the extent to which the nearest neighbor graphs are isospectral." It is computed on nearest-neighbour graphs of 10 sampled source words and their translations. "Note that (approximately) isospectral graphs need not be (approximately) isomorphic, but (approximately) isomorphic graphs are always (approximately) isospectral." (Section 2; Table 2 caption)
  - The link to performance: "The correlation between BDI performance and graph similarity is strong (≈ 0.89)." (Section 4.7, Figure 4). This rests on the 8 language pairs in Table 2.
  - Conditions where it fails (all with Conneau et al.'s adversarial method):
    - Language distance: "for Estonian and Finnish, the method fails completely. Only in less than 1/1000 cases does a nearest neighbor search in the induced embeddings return a correct translation of a query word." (Section 4.2) Table 2 gives P@1 of 0.00 for EN-ET and 0.09 for EN-FI, against 81.89 for EN-ES. The pair "Estonian-Finnish" is "reasonable and stable" at 29.62.
    - Domain mismatch: "When the two corpora are from different domains, performance is close to zero." (Section 4.3, on English-Spanish)
    - Embedding algorithm: "unsupervised BDI fails (even) for EN-ES when the two monolingual embedding spaces are induced by two different algorithms" (Section 4.4). Table 3 gives 81.89 for skip-gram against 0.00 for cbow.
- **Suggested wording:** The failure conditions are well supported, but the cell's "near-isomorphic" framing is the paper's interpretation, not something it tests directly. Suggest: "Works when the two spaces have similar structure (the paper's spectral similarity score tracks accuracy closely, ρ≈0.89 over 8 pairs); fails for distant languages, mismatched domains or different embedding algorithms". Avoid implying that exact or approximate isomorphism was tested as the cause. Two points need care:
  - The paper reports that the spaces are mostly not isomorphic, even for the pair that works well.
  - The measure is isospectrality, which is weaker than isomorphism, and the correlation is across only 8 language pairs.

## Anything else the proposal should know
- The paper is explicit that the failure is partly one of unstable training, not only of structure: "varying our random seed, performance for Estonian, Finnish, and Greek is sometimes (approximately 1 out of 10 runs) on par with Turkish." (footnote 5, Section 4.2). The sub-claim "fails when they are not" is therefore about one adversarial method, not about alignment in general.
- A weak signal rescues the failures: a seed dictionary of identical words gets 31.45 on EN-ET and 28.01 on EN-FI (Table 2). The authors conclude this "questions the true applicability of fully unsupervised approaches and suggests that it might often be better to rely on available weak supervision." (Section 4.2)
- Corpus size matters too: English-Spanish falls "from 81.19% to 46.52%" with smaller Wikipedia corpora (Section 4.3).
