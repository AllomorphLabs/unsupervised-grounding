# Power, sample size and multiplicity for binomial equivalence tests

## Sources

All read from downloaded raw text (HTML or PDF) on 2026-11-30.

1. SAS Institute. *SAS/STAT User's Guide*, POWER procedure, ONESAMPLEFREQ statement. https://support.sas.com/documentation/cdl/en/statug/63962/HTML/default/statug_power_sect006.htm. Read: the option and result-parameter tables and the TEST= definitions.
2. SAS Institute. *SAS/STAT 9.2 User's Guide*, POWER procedure, Example 67.2 "The Sawtooth Power Function in Proportion Analyses". https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/statug_power_sect017.htm. Read: the whole example.
3. statsmodels 0.16.0 documentation, `statsmodels.stats.proportion.power_binom_tost`. https://www.statsmodels.org/devel/generated/statsmodels.stats.proportion.power_binom_tost.html. Read: signature and notes.
4. Shieh, G. "Exact Power and Sample Size Calculations for the Two One-Sided Tests of Equivalence". PLOS ONE (2016). https://pmc.ncbi.nlm.nih.gov/articles/PMC5012670/. Read: abstract and introduction only (it treats mean equivalence, not a single binomial).
5. Lakens, D. *Improving Your Statistical Inferences*, chapter "Equivalence Testing and Interval Hypotheses". https://lakens.github.io/statistical_inferences/09-equivalencetest.html. Read: the passage on the 90% interval.
6. Lakens, D. *Improving Your Statistical Inferences*, chapter "Sample Size Justification". https://lakens.github.io/statistical_inferences/08-samplesizejustification.html. Read: the passage on power under a corrected alpha.
7. Li, K., Sinks, S., Sun, P. & Yang, L. "On the Confidence Intervals in Bioequivalence Studies". arXiv:2306.06698 (2023). https://arxiv.org/pdf/2306.06698. Read: the TOST and intersection-union passages. A preprint.
8. Rubin, M. "Inconsistent multiple testing corrections: The fallacy of using family-based error rates to make inferences about individual hypotheses". *Methods in Psychology* 10, 100140 (2024). https://arxiv.org/pdf/2401.11507. Read: abstract and sections on union-intersection and individual testing.
9. Lakens, D. "What's a family in family-wise error control?" (blog, 2020). https://daniellakens.blogspot.com/2020/03/whats-family-in-family-wise-error.html. Read: the opening.

## 1. Power and sample size

Exact power of the exact binomial TOST is the probability, under the assumed true proportion, of the rejection region where both one-sided exact tests reject. Sources 1 and 3 supply this directly:

- SAS: "TEST= EQUIV_EXACT specifies the exact binomial two-sided equivalence test based on a TOST (two one-sided tests) procedure." Its table of result parameters lists only "Power" for EQUIV_EXACT, while the normal-approximation equivalence tests also list "Sample size". So for the exact test SAS gives power at a chosen n, and the sample size has to be found by scanning n.
- statsmodels: `power_binom_tost` is "Power for exact binomial equivalence test"; "The power is the probability of the rejection region of the exact equivalence test under the alternative. The rejection region can be empty, for example if the equivalence region is narrow relative to the sample size. In this case the power is zero." The default alternative is the midpoint of the margins, which is 0.5 here.
- Shieh (source 4) argues for exact over approximate power: "there is no guarantee that the resulting sample size techniques will always give reliable performance." This is about mean equivalence, so it is only background here.

On the saw-tooth (source 2): "in statistical analyses of discrete data, such as tests of proportions, the power curve is often nonmonotonic. A small increase in sample size can result in a decrease in power, a decrease that is sometimes substantial." The cause: "the actual significance level ... for discrete tests strays below the target level and varies with sample size." Its advice: "you can achieve a locally maximal power by choosing a sample size corresponding to a spike on the sawtooth curve, and this choice is locally optimal regardless of the unknown value of the true proportion." That example is a one-sided test, and it cites Chernick & Liu (2002), which I did not read (see Not verified).

### Computed exact TOST power at true p = 0.5, alpha = 0.05 per side

"First n" is the smallest n reaching the target. "Safe n" is the smallest n from which power stays at or above the target for every larger n up to 600. "Dips" lists the n values above the first n where power falls back below the target.

| Margins | Target | First n | Dips after first n | Safe n |
|---|---|---|---|---|
| 0.35-0.65 | 80% | 96 (0.8157) | 97, 99 | 100 |
| 0.35-0.65 | 90% | 119 (0.9015) | 120, 121, 123, 125 | 126 |
| 0.40-0.60 | 80% | 214 (0.8061) | 215, 217, 219, 220, 222, 224, 226 | 227 |
| 0.40-0.60 | 90% | 268 (0.9011) | 269-274, 276, 278, 280 | 281 |
| 0.30-0.70 | 80% | 53 (0.8310) | 54, 56 | 57 |
| 0.30-0.70 | 90% | 67 (0.9136) | 68 | 69 |

For example, at 0.35-0.65 power is 0.8157 at n = 96, 0.7771 at n = 97 and 0.8067 at n = 100. These values match `power_binom_tost` in statsmodels 0.16 for n = 96, 97, 99, 100 (0.35-0.65) and n = 214 (0.40-0.60) to at least 5 decimals.

### Script (cross-checked against statsmodels as above)

```python
import numpy as np
from scipy.stats import binom

def reject_set(n, lo, hi, a=0.05):
    # exact TOST: reject H0a (p <= lo) if X >= c; reject H0b (p >= hi) if X <= c'
    xs = np.arange(n + 1)
    p_lo = binom.sf(xs - 1, n, lo)   # P(X >= x | p = lo)
    p_hi = binom.cdf(xs, n, hi)      # P(X <= x | p = hi)
    return xs[(p_lo <= a) & (p_hi <= a)]

def power(n, lo, hi, p=0.5, a=0.05):
    r = reject_set(n, lo, hi, a)
    return binom.pmf(r, n, p).sum() if len(r) else 0.0

for lo, hi in [(0.35, 0.65), (0.40, 0.60), (0.30, 0.70)]:
    for tgt in (0.8, 0.9):
        pw = [power(n, lo, hi) for n in range(1, 601)]
        first = next(n for n, v in enumerate(pw, 1) if v >= tgt)
        dips = [n for n in range(first, 601) if pw[n - 1] < tgt]
        print(lo, hi, tgt, first, dips)
```

## 2. Several equivalence claims

Within one claim (source 5): "Because both the test against the upper bound and the test against the lower bound needs to be statistically significant to declare equivalence (which as explained in the chapter on error control is an intersection-union approach to multiple testing) it is not necessary to correct for the fact that two tests are performed." Source 7 agrees: TOST "maintains the overall size-alpha test by decomposing the interval hypothesis into two size-alpha one-sided hypotheses and rejecting the null hypothesis only if both one-sided hypotheses are rejected."

Across separate claims, the sources I read do not give a rule specific to equivalence. They give the general distinction:

- Rubin (source 8): "separate individual inferences ... do not require an alpha adjustment. Only a statistical inference about the union alternative hypothesis 'H1,1 or H1,2' requires an alpha adjustment because it is based on 'at least one' significant result". Also: "the results of a union-intersection test only warrant a statistical inference about the associated joint hypothesis."
- Lakens (source 9) holds the opposite view: "When you perform multiple comparisons in a study, you need to control your alpha level for multiple comparisons." He adds: "when you do [test a hypothesis], and you make a claim based on a test, you need to control your error rates." He also quotes Bretz et al.: "it is not always clear which set of hypotheses should constitute the family."
- Lakens (source 6): "If researchers correct the alpha level when testing multiple hypotheses, the a-priori power analysis should be based on this corrected alpha level."

I found no source in this search that settles Holm versus none for several separate equivalence claims. The family definition is a design choice.

## What this means for the planned test

- At true p = 0.5 and 0.35-0.65 margins, exact TOST needs n = 96 independent pairs to first reach 80% power (n = 119 for 90%). Power then dips below 80% at n = 97 and 99, and stays at or above it from n = 100.
- Narrower margins cost a lot: 0.40-0.60 needs 214 pairs for 80% (safe from 227); wider 0.30-0.70 needs 53 (safe from 57).
- The saw-tooth means n should be fixed from the exact power function, not an approximate formula, preferably at a spike or at the "safe n". Sample sizes just above a spike lose power.
- If the several symmetries are tested with alpha corrected to alpha/k, the exact calculation must be rerun with the corrected alpha. The rejection region, and hence the saw-tooth positions, change.
- No correction is needed for the two one-sided tests inside one claim. Whether the several symmetry claims form one family is a pre-registration choice. Rubin supports unadjusted individual claims, and Lakens argues for adjustment, so the choice should be stated and justified.
- A joint claim that all symmetries hold would be an intersection-union test needing no alpha adjustment, but each one would still need its own power.

## Not verified

- Chernick, M. R. & Liu, C. Y. (2002). "The Saw-Toothed Behavior of Power Versus Sample Size and Software Solutions". *The American Statistician* 56(2), 149-155. Only an abstract-level listing was found, and I cited it through SAS.
- Berger, R. L. & Hsu, J. C. (1996). "Bioequivalence trials, intersection-union tests and equivalence confidence sets". *Statistical Science* 11(4), 283-319. The Project Euclid download was blocked, so I did not read the text. Source 7 is used for the intersection-union point instead.
- Lakens (2017) and Lakens, Scheel & Isager (2018): the 2017 PMC page read contained only references on this topic, and the 2018 text was not obtained.
- Regulatory guidance on multiple endpoints (for example FDA) and Quan et al. (2001) on multiple equivalence: not obtained.
