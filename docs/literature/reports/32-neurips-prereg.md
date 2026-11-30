# 32: NeurIPS pre-registration workshops 2020 and 2021 (what a pre-registration had to contain)

- **Read:** Not a paper. Read as text: the NeurIPS pages for 2020 (neurips.cc/virtual/2020/workshop/16158) and 2021 (neurips.cc/virtual/2021/workshop/21885); the organisers' site preregister.science (2021 edition, including "Important info and dates" and call for papers); its 2020 edition page (preregister.science/neurips2020.html); the author tutorial PDF (preregister.science/author-kit/preregistration_tutorial.pdf, the 2021 version, 4 pages); the PMLR volume 148 contents page (proceedings.mlr.press/v148/, 2020 workshop, preface plus 23 listed papers). I did not open individual proposals, the 2021 PMLR volume (if any), or any summary paper on the experiment's outcome; none was found on these pages.
- **Version:** NeurIPS 2020 workshop (11 Dec 2020); NeurIPS 2021 workshop (13 Dec 2021). PMLR vol. 148 published 8 July 2021.

## What it does
Two workshops that ran a trial of "pre-registered" publication for machine learning. The 2020 abstract: "A pre-registered paper is a regular paper that is submitted for peer-review without any experimental results, describing instead an experimental protocol to be followed after the paper is accepted." The 2021 abstract says it proposes "a full pre-registration review-cycle", following "an initial small-scale trial of pre-registration in computer vision (Henriques et al., 2019) and ... a successful pilot study in pre-registration at NeurIPS 2020 (Bertinetto et al., 2020)".

## Data and pairing
Not applicable (not an alignment paper).

## Symmetries and errors
Not applicable.

## Partial overlap
Not applicable.

## Main results (what the workshops produced)
- **Two-stage process.** preregister.science (2021): "The review cycle for a pre-registered study consists of two stages: the proposal paper and the results paper. These stages reflect the exploratory (hypothesis generation) and confirmatory (hypothesis testing) phases of research."
- **Stage 1, the proposal paper.** "the experimental section must only contain a description of experiments and protocol, and what conclusions can be drawn in different cases, without the results themselves." Length: "We recommend 4 pages, but we allow up to 5 pages (excluding references)". Submitted anonymously, with a rebuttal period.
- **Stage 2, the results paper.** "The results paper consists of just the 'experimental results' and 'conclusions' sections of standard publications. This will be appended to the proposal paper to form the complete document." Tutorial 3.2: "The full paper, comprising the collation of both proposal and result, will undergo a further review to verify that the protocol has been respected and published with the PMLR journal."
- **Where published.** Proposals: "Pre-registered papers will be published at the workshop, which is non-archival." Full papers: "will each published as a journal in a PMLR volume" (as written, 2021 page). The 2020 full papers are PMLR volume 148, "Published as Volume 148 ... on 08 July 2021", 23 listed items plus a preface.
- **Timeline 2021.** Proposals due 19 Sept 2021; review 1-8 Oct; rebuttal to 22 Oct; decisions 1 Dec; camera-ready 13 Dec (workshop day); results papers due 30 April, extended to 7 May 2022. (The 2020 page gives decisions "by October 30th" and results "April, 2021 (tentative)", extended to 7 May.)
- **Accepted proposals, 2021 list:** 10 titles shown on the website table (IDs 3 to 29). The 2020 workshop schedule lists contributed talks and a poster session. No summary paper or table of outcomes (how many proposals completed results, how many were positive or negative) was found.

## Points that bear on the project
- **What had to be fixed in advance:** the tutorial (3.1) asks for an experimental protocol "to the degree that a competent researcher working in the area could carry out the experiments without further communication", covering "Ablative studies", "Important hyper-parameters and hyper-parameter search", "Baselines and recent methods to compare against".
- **Hypotheses and outcomes:** the protocol should say "what conclusions can be drawn in different cases" and may "speculate on what results are expected or what their significance would be for different outcomes". The "Falsified if" column of the proposal's hypotheses table fits this.
- **Preliminary results are allowed in the proposal:** "it is allowed to include in the proposal paper the results of preliminary experiments that serve to validate the initial intuitions and motivate the experimental protocol. You should make clear the extent to which data has been explored." This matches the project's tuning on a pilot world, if the extent is stated.
- **Hyperparameter search may be documented rather than exhaustive:** option 3 in the tutorial is "Manual search (documenting the number of trials) in Dataset 1, followed by evaluation with the same hyper-parameters in Dataset 2", which resembles freezing the method on pilot and calibration worlds before the main worlds.
- **Review criteria:** "(1) Are the experiments appropriate for validating the core hypothesis of the work? (2) Is the experimental protocol description sufficient to allow reproduction of the experiments?" Reviewers are told they "must assess these arguments together with the quality of the experimental design, rather than comparing numeric results" (abstract). Stage 2 review "will aim to ensure that the authors have performed a good-faith attempt to complete the experiments described in their proposal paper." Publication is "irrespective of the results achieved" (tutorial, section 2).
- **Not required by the trials (as read):** no timestamped public registry or hash of the protocol; no fixed analysis code; no equivalence bounds or thresholds are mentioned. The trial's "registration" was acceptance of the proposal paper at the workshop. Whether any of the project's extra commitments (published thresholds before runs) go beyond it is for the caller to judge.

## Could not determine
- Whether a summary or retrospective paper on the 2020/2021 experiment exists (none linked from these pages; the 2020 Henriques et al. 2019 and Bertinetto et al. 2020 references were not read).
- Whether a 2021 PMLR volume was published, and how many 2021 proposals produced results papers.
- Any rule on how strictly the stage 2 review checked deviations from the protocol, beyond "good-faith attempt" and "verify that the protocol has been respected".
- The 2020 tutorial text itself (only the 2021 tutorial was read).
