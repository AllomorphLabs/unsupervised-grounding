# Source 5: wav2vec-U, unsupervised speech recognition (Baevski et al., 2021)

- **Read:** Full text from the arXiv HTML (main text, Sections 1-9, Appendix A hyperparameter ablations, reference list), converted to text and searched for confusion, symmetry, pairing and model-selection passages. Figures were not viewed, only their captions.
- **Version:** arXiv 2105.11084 (HTML as served on 2026-11-30); NeurIPS 2021 per the brief.

## What it does
It asks whether speech can be mapped to phonemes using only unlabelled audio and unlabelled text. Audio is embedded with a frozen, pretrained wav2vec 2.0 model, segmented by k-means, and fed to a small generator (one temporal convolution, "about 90k parameters"). A discriminator is trained to tell the generator's phoneme sequences from phonemised unlabelled text, so the mapping is learned adversarially. An unsupervised cross-validation metric (language-model NLL plus vocabulary usage) is used for model selection. Optional self-training with an HMM and fine-tuning follows.

## Data and pairing
- Modalities or data sources aligned: speech audio (wav2vec 2.0 block-15 features, k-means segments) and phonemised text (Sec. 3, 4).
- Are the models trained on the same data, on different data from the same source, or on different modalities? Different modalities. The audio side uses a pretrained wav2vec 2.0 ("publicly available English model pre-trained on 53k hours of Libri-Light" or XLSR-53, Sec. 3.2). The text side is phonemised by an off-the-shelf tool. In the "matched" TIMIT setting "the unlabeled text data is simply the transcriptions of the unlabeled audio data but unpaired" (Sec. 6.2). The unmatched setting excludes the audio's transcriptions.
- **Is any paired data used:**
  - Alignment fitting: no. "learn a mapping ... using no supervision" (Sec. 3.2); the abstract says "without any labeled data".
  - Pretrained features: wav2vec 2.0 was trained without labels, but it is pretrained on large audio corpora (see above).
  - Text side: a phonemiser/lexicon is required: "We use off-the-shelf tools" (Sec. 3.4); G2P "uses the CMU dictionary to look up English word pronunciations" (Sec. 5.2). The Discussion says "Our approach requires tools to phonemize text for the language of interest."
  - Layer choice: the audio block was chosen with labelled data. "we train supervised phoneme recognizers with a CTC loss on top of the frozen representations of each of the 24 blocks" and evaluate "with respect to the phonemized transcriptions of Librispeech dev-other" (Sec. 3.2). "block 15 as the representation ... in all subsequent experiments."
  - TIMIT text: phonemes come from the dataset's time-aligned phonetic annotations, mapped to 39 phonemes (Sec. 5.2).
  - Hyperparameters and checkpoints: chosen with the unsupervised metric: "We use the metric for early stopping, selecting a random seed, and hyper-parameter selection (λ, γ, η)" (Sec. 4.3); per language "using the unsupervised cross-validation metric" (Sec. 5.3). Labelled dev data was used only to validate that metric on TIMIT: "the unsupervised metric has only between 0.3-1.2 higher PER compared to using a labeled development set" (Sec. 4.3, Fig. 7).
  - Self-training: HMM pseudo-labels come from the GAN output, not from labels (Sec. 6.5).
- Known ground truth: yes. Transcripts exist for the evaluation sets, and it is scored by phoneme or word error rate (Sec. 5, 6).

## Symmetries and errors
- Symmetries or unresolvable ambiguities: not stated. No such passage found.
- **Predicts in advance which items will be confused?** No. Not stated.
- Measures which items get confused? Not stated. Only aggregate PER/WER is reported; no per-phoneme confusion analysis was found. Text hits for "confus" were only in the Table of Contents.
- Near-symmetries, graded confusion, symmetry breaking: not stated. The nearest content is the failure-mode discussion: the vocabulary-usage term "identifies degenerate models which output fluent but trivial transcriptions" (Sec. 4.3), and Fig. 5 reports "%-converged (PER < 40)" over 20 seeds.

## Partial overlap
Not stated for the two modalities as such. The unmatched TIMIT setup has text that "does not contain the transcriptions for the audio data" (Sec. 6.2), but this is a different sentence set from the same domain. Fig. 8 varies the amount of audio and text separately ("only about 3,000 sentences of text data are sufficient", Sec. 6.6).

## Main results
- TIMIT: PER "from 26.1 to 11.3" versus the previous best unsupervised method (abstract); core-test PER 12 in the matched setup versus 8.3 for the supervised state of the art (Sec. 6.2).
- Librispeech: WER 5.9 on test-other (abstract), with self-training.
- Nine other languages, including low-resource Kyrgyz, Swahili and Tatar (abstract; Sec. 6.3-6.4).
- Data need: 9.6 h of audio still gives "excellent performance" (Sec. 6.6).

## Points that bear on the project
- Claim 2 in a different domain: the two sides are aligned with no paired examples, but only the text side is trained from scratch. "frozen wav2vec 2.0 representations" supply the audio side (Sec. 4.1, 5.3). Each side is thus not trained from scratch on its own stream.
- Anchoring by tools: the text side needs a lexicon-based phonemiser. "Our approach requires tools to phonemize text" (Sec. 8).
- Labelled data appears in design choices: the choice of block 15 used supervised phoneme probes (Sec. 3.2). Hyperparameter selection avoids labels, using the unsupervised metric (Sec. 4.3).
- Reported failure is aggregate: it counts seeds that converge ("%-converged (PER < 40)", Fig. 5) rather than analysing which phonemes are confused.
- Related-work framing: the text links the method to unsupervised machine translation (Conneau et al., 2018): "Our work follows similar steps than in unsupervised machine translation: pretraining, then unsupervised alignment and finally semi-supervised learning" (Sec. 7).

## Could not determine
- Whether the appendix tables contain any per-phoneme results: only the text of Appendix A was searched, with no confusion-related hits. Figures were not viewed.
