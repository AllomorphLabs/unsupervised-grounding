# Equivalence testing for the swap rate

Method notes for the pre-registration's test of H3's exact-symmetry prediction: across independent
pairs, interchangeable entities are swapped half the time. Each note was written from sources read
as raw text, with verbatim quotes:

- [equivalence-margins-tost.md](equivalence-margins-tost.md): how to set and justify the margin,
  and the exact binomial two one-sided tests (TOST). 7 verified sources.
- [equivalence-power-multiplicity.md](equivalence-power-multiplicity.md): power, sample size, and
  testing several symmetries. 9 verified sources, with the power script.
- [equivalence-within-pair-bayesian.md](equivalence-within-pair-bayesian.md): checking that a pair
  commits to one naming, and Bayesian alternatives. 7 verified sources.

## The idea in brief

An ordinary test can't show that a swap rate *is* 50%: failing to find a difference may only mean
too few pairs. An equivalence test fixes a margin in advance (say 35-65%) and tests two one-sided
hypotheses, that the rate is above the lower bound and below the upper one. If both are rejected,
the rate is shown to lie inside the margin. Equivalently, the 90% exact (Clopper-Pearson) interval
for the swap rate lies inside the margin (α = 0.05 per side).

## Findings

1. **The proposal's sample size is too small.** It says a swap rate within roughly 35-65% "takes
   about 30-50 independent pairs per condition". By exact calculation, if the true rate is 50% and
   α = 0.05 per side, 35-65% needs **100 pairs for 80% power** (126 for 90%). At 30 pairs the test
   can't declare equivalence at all, even if the pairs split 15/15; at 50 pairs its power is about
   33%. Wider margins cost less (30-70%: 57 pairs for 80%), narrower ones far more (40-60%: 227).
   Three independent calculations agree (the power note, the margins note, and a check in the main
   session). The 30-50 figure matches a ±15% confidence interval, a different and easier target.
2. **Power zig-zags with the number of pairs** (the binomial "saw-tooth"): at 35-65% it first
   reaches 80% at 96 pairs, falls below at 97 and 99, and stays above from 100. The number of pairs
   should be fixed from the exact power function, at a value from which power stays above target.
3. **The margin needs a stated reason.** The sources prefer a margin set by theory or by what a
   given rate would mean for the claim; a margin set by what the budget allows is acceptable if it's
   said to be that, with the detectable range given.
4. **Inconclusive is a possible outcome.** If neither the equivalence test nor an ordinary test is
   significant, the result is "inconclusive", not support for 50%.
5. **Several symmetries.** No correction is needed for the two one-sided tests within one claim.
   Whether several symmetry claims form one family needing correction is disputed (Rubin argues no
   adjustment for separate claims; Lakens argues for it); it's a pre-registration choice to state
   and justify. If corrected (α/k), the exact power must be recomputed with the corrected α.
6. **Within a pair, the episode is the unit, not the sentence.** Sentences within an episode aren't
   independent. A pre-registered threshold on each pair's share of episodes using one naming, with
   an exact or cluster-bootstrap interval against the nearer end, matches the claim more directly
   than a bimodality test (which checks "more than one mode", not "modes at 0 and 1").
7. **Bayesian alternatives give the same answer in practice.** Once error rates are matched, TOST,
   a highest-density interval inside a region of practical equivalence (HDI-ROPE), and a Bayes-factor
   interval test have nearly the same power. HDI-ROPE can use the same margins; a Bayes factor would
   need a justified prior on the alternative. Reporting one alongside TOST is a matter of
   presentation, not sensitivity.

## Still open for the pre-registration

Decide before the pre-registration is written (status as of 30 November):

1. **The reason for the 35-65% margin** (the margin and ~100 pairs are decided; the written
   justification isn't).
2. **D2:** correct across the exact symmetries (Holm) or treat each as a separate claim.
3. **D3:** the within-pair threshold (share of episodes with one naming) and the minimum episodes per pair.
4. **D4:** whether to report HDI-ROPE alongside TOST.

## Decisions for the pre-registration

- **D1. Margin and number of pairs: decided** (proposal edit 15, option a): 35-65% with about 100
  pairs per exact-symmetry condition. The reason for the margin is still to be written.
- **D2. Correction across symmetries:** none (each symmetry a separate claim) or Holm across the
  exact symmetries, matching the proposal's use of Holm for H2.
- **D3. The within-pair threshold:** the share of a pair's held-out episodes that must use one naming
  (for example 95%), and the minimum number of episodes per pair.
- **D4. A Bayesian report alongside:** HDI-ROPE with the same margins, as a secondary description,
  or none.

## Draft wording for the pre-registration (to be completed once D1-D4 are settled)

> **Exact symmetries (H3).** For each exact symmetry, the swap rate is the share of independent
> pairs whose selected mapping exchanges the symmetric entities. It is tested for equivalence to 50%
> with two one-sided exact binomial tests at α = [0.05 / corrected], with equivalence bounds of
> [35% and 65%], fixed in advance because [reason]. Equivalence is declared if both one-sided tests
> reject, equivalently if the [90%] Clopper-Pearson interval lies within the bounds. With [N]
> independent pairs per condition, chosen from the exact power function, the test has at least
> [80%] power if the true rate is 50%. A result where neither this test nor a two-sided binomial
> test of 50% is significant is reported as inconclusive. Restarts within a pair are summarised, not
> counted. Within each pair, partial confusion is checked by the share of held-out episodes decoded
> with one naming of the symmetric entities; a pair passes if this share is at least [95%], judged
> by an exact interval with episodes as the unit. [HDI-ROPE with the same bounds is reported as a
> secondary description.]
