# Source 33: van Miltenburg et al. (2021), Preregistering NLP research

- **Read:** full text and Appendix A of the arXiv HTML (arxiv.org/html/2103.06944), converted to text with a script. Section numbers below are the paper's. The published venue was checked by a Crossref title search only; the NAACL text was not read.
- **Version:** arXiv v2, 23 Mar 2021. Crossref lists the published version in the NAACL-HLT 2021 proceedings (DOI 10.18653/v1/2021.naacl-main.51).

## What it does
A discussion paper arguing that NLP researchers should preregister. It explains how preregistration works (§2), proposes question lists for NLP paper types (§3, Appendix A), and argues for registered reports (§4). It covers feasibility (§5), common objections (§6) and limitations (§7). The authors say the goal "is to elicit a discussion in the NLP community, which we hope to synthesise into a general NLP preregistration form in future research" (Abstract).

## Data and pairing
Not applicable (methods paper). No models, alignment or paired data.

## Symmetries and errors
Not applicable. The only error-related content is the error-analysis question list (Table 3, §A.8.2), noted below.

## Partial overlap
Not applicable.

## Main results
No empirical results. The paper makes recommendations.

- **What a preregistration contains (§2).** "you enter the hypotheses, design, and analysis plan of your study on a website like the Open Science Framework, AsPredicted, or ResearchBox. These sites provide a time stamp". The AsPredicted form (Table 1) asks about: data collection, hypothesis, dependent variable, conditions, analyses, outliers and exclusions, sample size, and "Other".
- **Dependent variables and thresholds (§2).** "This includes cutoff points that will be used to discretise continuous variables".
- **Exclusions (Table 1).** "Describe exactly how outliers will be defined and handled, and your precise rule(s) for excluding observations." The answer must be "detailed enough so that other researchers are able to reproduce the study" (§2).
- **Sample size and stopping (§2).** The form asks how much data will be collected "so as to prevent optional stopping (where researchers keep collecting data until the results are in line with their preferred hypothesis)". Footnote 4: "at this point it is good to justify the sample size, e.g. by using a power analysis."
- **Exploratory versus confirmatory (§1).** "preregistration allows us to distinguish between exploratory and confirmatory research. Exploratory research does not require preregistration... Any pattern you come across during exploratory research, allows us to draw up hypotheses. For a subsequent confirmatory study you could/should preregister to test those hypotheses. By explicitly marking (parts of) your study as exploratory or confirmatory, it is easier to understand the status of your results." Table 1 also lets authors list "secondary analyses, variables collected for exploratory purposes, [or] unusual analyses" under "Other" (§2).
- **Deviations (§2).** "But there are usually unforeseen circumstances that force you to change your study. This is fine, if the changes are clearly specified (including the reasons for those changes) in your final report". Registered reports likewise allow deviations, "but these should be identified in the final report" (§4).
- **Computational and ML specifics.** The paper has no dedicated ML section. Table 2 lists questions for analysis, experiment and reproduction papers, including "What parameter settings will you use?" and "What data will you use, and how is it split in train/val/test?" The engineering-experiment form (§A.3) adds:
  - "What software libraries will you use?"
  - "What hardware will you use?"
  - "What parameter settings will you use?"
  - "How is the data split in train/val/test?"
  - "If automatic: what metric(s) (including implementation) will you use, and how will they be configured?"

  It also asks "(a) How familiar are you with the data? (b) To what extent are your hypotheses informed by yourself or others interacting with this data?... (c) Are you planning to collect additional data to validate your approach?" Random seeds, compute budget and run-count or restart handling are not stated.
- **Template or checklist.** Question lists, not a single form, are proposed for each paper type in Appendix A:
  - the engineering-experiment list (15 questions, §A.3);
  - a reproduction list (§A.5), which asks "What constitutes a successful reproduction? What constitutes an unsuccessful reproduction? What is the margin of error?";
  - lists for corpus analysis, resource and survey papers;
  - error-analysis questions (§A.8.2), including "When does something count as an error?", "What kinds of errors do you expect to find?" and "How will you sample the outputs to analyse?"

  These are "an initial list" and "a starting point for discussion" (§8, §A.6).
- **Pre-existing data (§A.1).** "it is typically fine to preregister your study if the train/eval/test data is available but system outputs and evaluation scores are not. When authors are transparent in their data sharing policy, we can reconstruct the timeline of events before and after the preregistration".
- **Registered reports (§4).** Authors submit a plan for review before the study. Once it is accepted, "the authors receive the guarantee that, if they carry out the study according to plan, their work will be published." The paper adds that "reviews may actually correct flaws in the research design, meaning that we reduce the chance of running an expensive study all for nothing". It says it knows of no NLP journals offering them.
- **Privacy and timestamps (§6).** A preregistration can be kept private until the research is finished. Preregistrations are time-stamped, and "The Open Science Foundation allows for a 4-year embargo" (footnote 8).
- **Limitations (§7).** Three limitations are cited from van 't Veer and Giner-Sorolla (2016): flexibility ("there may be gaps in the preregistration, which still allow for flexibility in the analysis"), fraud, and applicability. §7 also notes that "large parts of NLP are pre-theoretical".

## Points that bear on the project
- The project's rule that predictions, thresholds and tests are fixed before the main conditions run matches §2: the hypotheses, design and analysis plan are entered before the study, on a site that provides a time stamp.
- Pilot-then-frozen-method: §A.1 and §A.3(10) address data that already exist and ask how far hypotheses were informed by interacting with it. §5 says that after pre-existing data, "it is good to follow up positive results with a pre-registered replication", for example "a new test set". This resembles the project's pilot, calibration and fresh main worlds.
- Deviations must be reported with reasons (§2). The paper does not say how thresholds or equivalence bounds should be set, and it does not mention equivalence tests or confusion matrices.
- The §A.8.2 error-analysis questions ask for expected error kinds and a definition of "error" in advance. This is a coarse counterpart to the project's pre-registered confusions.
- Reporting of negative results is supported only through registered reports (§4), "positive results are equally likely to be published as negative results"; no instruction on reporting every control is given.

## Could not determine
- Whether the NAACL camera-ready differs from arXiv v2 (not read).
- Anything about seeds, compute, repeated runs or the unit of analysis for ML experiments: not stated.
