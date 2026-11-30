# The within-pair check and Bayesian alternatives

No source found tests exactly "a proportion within each unit is near 0 or 1, across many units". This note gives the building blocks the sources do cover and says where they fall short.

## Sources

All seven were downloaded as raw text and the quotes below read in that text.

1. Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*. https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/ (full text, open copy).
2. Kruschke, J. K. & Liddell, T. M. (2018). Bayesian data analysis for newcomers. *Psychonomic Bulletin & Review*. https://link.springer.com/article/10.3758/s13423-017-1272-1 (full text, open access).
3. Campbell, H. & Gustafson, P. (2022). re:Linde et al. (2021): the Bayes factor, HDI-ROPE and frequentist equivalence tests can all be reverse engineered, almost exactly, from one another. https://arxiv.org/abs/2104.07834 (full text of the preprint).
4. Wagenmakers, E.-J. et al. (2018). Bayesian inference for psychology. Part I: theoretical advantages and practical ramifications. *Psychonomic Bulletin & Review*. https://pmc.ncbi.nlm.nih.gov/articles/PMC5862936/ (full text).
5. Pfister, R., Schwarz, K. A., Janczyk, M., Dale, R. & Freeman, J. B. (2013). Good things peak in pairs: a note on the bimodality coefficient. *Frontiers in Psychology*, 4, 700. https://doi.org/10.3389/fpsyg.2013.00700 (full text).
6. Cameron, A. C. & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*. http://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf (author's full copy).
7. Shan, G. (2022). Conservative confidence intervals for the intraclass correlation coefficient for clustered binary data. *Journal of Applied Statistics*, 49(10). https://pmc.ncbi.nlm.nih.gov/articles/PMC9225324/ (abstract read).

## 1. Testing that a pair commits to one naming

**Per-unit equivalence against 0 or 1 with a margin.** This is TOST applied per pair, with a bound at each end of the scale. Lakens describes the general logic: "an upper and lower equivalence bound is specified based on the smallest effect size of interest", and "when both these one-sided tests can be statistically rejected, we can conclude that −ΔL < Δ < ΔU" (source 1). For this check only one side matters per pair: reject "the share using the majority naming is below 1 − ε". An exact one-sided binomial bound, or a cluster-aware interval (below), is the natural form. Source 1 says only that bounds should be prespecified; it gives no guidance on choosing ε, and no source treats a proportion at the boundary specially. Source 7 notes that "when sample size is small to medium, or correlation or response rate is near the boundary, asymptotic intervals often do not have satisfactory performance with regard to coverage". That argues for exact or bootstrap intervals over Wald intervals when proportions sit near 0 or 1.

**Tests of bimodality across pairs.** Pfister et al. describe the bimodality coefficient (BC): "values exceeding 0.555 are taken to indicate bimodality". They warn that "a probability density function for the BC, however, cannot be derived (Knapp, 2007). This is a major drawback because it precludes a thorough null-hypothesis significance test", and offer "a suitable alternative test for bimodality … the dip test (Hartigan and Hartigan, 1985) that probes for deviations from unimodality" (source 5). Both only ask whether a distribution has more than one mode. Neither asks whether the modes sit at 0 and 1, so pairs piled at 0.3 and 0.7 would pass. The BC also misclassifies some skewed unimodal shapes ("classified erroneously as bimodal"). A bimodality test would need to be paired with a check that nearly all mass lies near the ends.

**Mixture of two point masses versus a continuous distribution; beta-binomial overdispersion.** No source read covers these. They are natural candidates (a beta-binomial with both shape parameters small is U-shaped), but nothing verified supports a specific procedure. See "Not verified".

**A pre-registered threshold.** A simple rule: a pair "commits" if at least 1 − ε of its decoded sentences use one naming, and the check passes if the share of committing pairs exceeds a fixed value. This follows the prespecification advice in source 1. No source evaluates such a rule.

**Sentences within an episode are not independent.** Cameron and Miller: "Failure to control for within-cluster error correlation can lead to very misleadingly small standard errors, and consequent misleadingly narrow confidence intervals, large t-statistics and low p-values", and cluster-robust errors can be "several times larger than default standard errors that ignore such correlation" (source 6). The remedy is to take the cluster (here the episode) as the unit. Their pairs cluster bootstrap: "form G clusters … by resampling with replacement G times from the original sample of clusters". Two cautions from the same source: "larger and fewer clusters have less bias but more variability", and "there is no general solution to this trade-off". It is about regression, not a single proportion, so applying it here is by analogy. Source 7 covers clustered binary data, but only for the intraclass correlation.

## 2. Bayesian alternatives to TOST

**ROPE with HDI.** Kruschke and Liddell: "If the ROPE completely excludes the 95% HDI, then the ROPE'd value is rejected … If the ROPE completely includes the 95% HDI, then the ROPE'd value is accepted for practical purposes … If the ROPE and 95% HDI only partially overlap, then remain undecided" (source 2). The ROPE "defines values that are equivalent to the null for practical purposes". The decision needs a prior on the swap rate (for example a Beta prior). Source 2 traces the idea to Serlin and Lapsley's "good-enough belt". It points to a webpage for a comparison with equivalence testing and gives none itself.

**Bayes factors for a point null.** The Bayes factor "mechanically assesses each model's one-step-ahead predictive performance", so it "can quantify evidence in favor of ℋ0" (source 4). Source 2 gives thresholds: "When the Bayes factor exceeds a critical threshold, say 10, we decide to accept the winning model and reject the losing model", with 3 to 10 "moderate" and above 30 "very strong". Source 4 has a binomial example: ℋ0: θ = θ0 against ℋ1: θ ~ Uniform(0, θ0); with n successes in a row the Bayes factor "equals n + 1, regardless of θ0", while absolute fit can be poor. The Bayes factor measures only relative support.

**Pros and cons, as stated.**
- Kruschke and Liddell: "Default alternative priors often are not representative of theoretically meaningful alternative priors"; "The Bayes factor indicates nothing about the magnitude of the effect or the precision of the estimate of the magnitude"; and it "can accept a null prior even when there is poor precision in the estimate" (source 2).
- Wagenmakers et al. list as Bayes factor benefits that it can quantify evidence for ℋ0, allows evidence "to be monitored as data accumulate", and does "not depend on unknown or absent sampling plans"; they accept that "the Bayes factor does not quantify absolute fit" (source 4).
- Campbell and Gustafson recalibrated TOST, HDI-ROPE and the Bayes factor interval null to the same maximum Type I error rate: they then "all have similar—almost exactly—type 2 error rates", and "any advocating for frequentist testing as better or worse than Bayesian testing in terms of empirical findings seems dubious at best" (source 3).

## What this means for the planned tests

- No source read gives a worked point-null Bayes factor for a binomial swap count against 0.5. Source 2 warns default alternative priors may not be meaningful, so the prior would need fixing and justifying in advance.
- Source 3 (a simulation of t-test-type problems, not binomial counts) found that, once Type I error is matched, TOST, HDI-ROPE and the Bayes factor interval null have nearly the same power. Reporting Bayesian versions alongside TOST is then a choice of principle and communication, not of sensitivity.
- Source 2's HDI+ROPE rule can use the same margins as the TOST bounds. No source shows how closely the decisions agree for binomial data.
- For the within-pair check, the sentence is not the unit. Source 6 supports treating episodes as clusters with a cluster bootstrap or cluster-robust interval, and warns that few clusters make this unreliable, so the number of held-out episodes per pair matters.
- Bimodality tests (source 5) check "more than one mode", not "modes at 0 and 1". A pre-registered threshold on each pair's share, with a per-pair equivalence test against the nearer end, matches the claim more directly.
- Source 7 indicates near-boundary proportions break asymptotic intervals, so exact or bootstrap intervals are indicated. No source verified here reports their coverage near 0 or 1 for clustered data.

## Not verified

- Linde, Tendeiro, Selker, Wagenmakers & van Ravenzwaaij (2023), *Psychological Methods* 28(3), 740–755: only its abstract and the quotation of its conclusion in source 3 were seen; the full text could not be downloaded.
- Hartigan & Hartigan (1985), the dip test: known only through source 5's description.
- Beta-binomial overdispersion tests (for example Tarone's), Rao–Scott design-effect corrections, and tests of a two-point-mass mixture: no open full text was found.
- Lakens, Scheel & Isager (2018), the equivalence-testing tutorial: not downloaded.
- Wagenmakers (2007) and Rouder et al. (2009) on default Bayes factors: not read.
