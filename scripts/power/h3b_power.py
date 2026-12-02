"""Simulated power of the pre-registered H3 (b) tests (pre-registration, Section 3.3).

Each simulated study draws, for every pair of the ladder, flow, object and intervention conditions,
whether its selected reading is the relabelled one, from an assumed curve: confusion falls from 50%
towards 0 as a logistic function of the log violation rate, half-way at ``v50``. The curves are
scenarios, not measurements. Two tests are run on each study:

- the pooled rank test: Spearman's correlation between violation rate and confusion, one-sided,
  by a permutation test of the scores across pairs;
- the one-curve test: a likelihood-ratio test of a logistic regression of confusion on log
  violation rate against one with a separate intercept per kind of breaking (3 degrees of freedom).

``shift`` makes the object ladder behave as if its violation rates were that many times their
computed values: one kind off the curve. CPU-only; needs scipy and statsmodels, which the project
does not depend on:

    uv run --with statsmodels python scripts/power/h3b_power.py
"""

import warnings

import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2, spearmanr

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)

# (kind, violation rate in %, pairs), from the pre-registration's world table.
LEVELS = (
    [("ladder", v, 15) for v in (1.22, 5.35, 14.66, 20.73)]
    + [("flow", v, 15) for v in (1.23, 5.34, 14.45)]
    + [("objects", v, 15) for v in (1.13, 4.40, 11.89)]
    + [("interventions", v, 10) for v in (2.15, 7.08, 16.72)]
)
KINDS = sorted({k for k, _, _ in LEVELS})


def confusion(v, v50, steep=0.7):
    return 0.5 / (1 + np.exp((np.log(v) - np.log(v50)) / steep))


def study(v50, shift):
    kinds, x, y = [], [], []
    for kind, v, n in LEVELS:
        seen = v * (shift if kind == "objects" else 1)
        y += list(rng.random(n) < confusion(seen, v50))
        x += [np.log(v)] * n
        kinds += [kind] * n
    return kinds, np.array(x), np.array(y, float)


def rank_test(x, y, perms):
    r = spearmanr(x, y).statistic
    null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(perms)])
    return np.mean(null <= r) < 0.05


def one_curve_test(kinds, x, y):
    x0 = sm.add_constant(x)
    dummies = np.array([[k == q for q in KINDS[1:]] for k in kinds], float)
    try:
        l0 = sm.Logit(y, x0).fit(disp=0).llf
        l1 = sm.Logit(y, np.column_stack([x0, dummies])).fit(disp=0).llf
    except Exception:
        return False
    return chi2.sf(2 * (l1 - l0), len(KINDS) - 1) < 0.05


for v50 in (2.0, 5.0, 10.0):
    hits = [0, 0]
    reps = 300
    for _ in range(reps):
        kinds, x, y = study(v50, 1.0)
        hits[0] += rank_test(x, y, 300)
        hits[1] += one_curve_test(kinds, x, y)
    line = f"v50 {v50:>4}%: rank test power {hits[0] / reps:.2f}"
    line += f", one-curve false alarms {hits[1] / reps:.2f}"
    for shift in (2.0, 3.0, 5.0, 10.0):
        n = 200
        power = sum(one_curve_test(*study(v50, shift)) for _ in range(n)) / n
        line += f", objects x{shift:g} {power:.2f}"
    print(line, flush=True)
