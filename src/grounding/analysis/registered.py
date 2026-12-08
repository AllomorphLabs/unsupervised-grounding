"""The pre-registered tests of H2, H3 and H4 (pre-registration, Sections 5.2-5.4 and 5.6), as code,
written before any main condition has run. Each function takes per-pair results and returns its
statistic, its p-value(s) and the decision the pre-registration attaches to it. H1's measures are in
``grounding.analysis.h1``. Accuracies are shares (0-1); margins given in points are converted.

Permutation tests are exact when the number of rearrangements is at most ``EXACT``, and otherwise
use ``MC`` random rearrangements from a fixed seed (the p-value counts the observed arrangement).
Needs the ``analysis`` dependency group (scipy, statsmodels).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

EXACT = 2**20
MC = 200_000
SEED = 20261206
ALPHA = 0.05


@dataclass(frozen=True)
class Result:
    statistic: float
    p: float | tuple[float, ...]
    decision: bool | str
    note: str = ""


# -- permutation tests ----------------------------------------------------------------------------
def paired_sign_flip(d, margin: float = 0.0) -> float:
    """One-sided p-value that the mean of ``d`` exceeds ``margin``: sign flips of ``d - margin``
    (§5.2: the paired test against the co-occurrence control)."""
    x = np.asarray(d, float) - margin
    n = len(x)
    obs = x.mean()
    if 2**n <= EXACT:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        means = (signs * x).mean(1)
        return float((means >= obs - 1e-12).mean())
    rng = np.random.default_rng(SEED)
    signs = rng.choice((1.0, -1.0), size=(MC, n))
    means = (signs * x).mean(1)
    return float(((means >= obs - 1e-12).sum() + 1) / (MC + 1))


def two_sample(x, y, delta: float = 0.0) -> float:
    """One-sided p-value that mean(x) - mean(y) exceeds ``delta``: the labels permuted over
    ``x`` and ``y + delta`` (§5.2's scrambled-world comparison, §5.4's level comparisons)."""
    a = np.asarray(x, float)
    b = np.asarray(y, float) + delta
    pooled = np.concatenate([a, b])
    na, n = len(a), len(a) + len(b)
    obs = a.mean() - b.mean()
    if math.comb(n, na) <= EXACT:
        diffs = []
        tot = pooled.sum()
        for idx in itertools.combinations(range(n), na):
            s = pooled[list(idx)].sum()
            diffs.append(s / na - (tot - s) / (n - na))
        diffs = np.array(diffs)
        return float((diffs >= obs - 1e-12).mean())
    rng = np.random.default_rng(SEED)
    cnt = 1
    for _ in range(MC):
        p = rng.permutation(pooled)
        cnt += p[:na].mean() - p[na:].mean() >= obs - 1e-12
    return float(cnt / (MC + 1))


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    """Holm's step-down procedure: {name: rejected}."""
    order = sorted(pvals, key=pvals.get)
    out, stop, m = {}, False, len(order)
    for i, k in enumerate(order):
        if stop or pvals[k] > alpha / (m - i):
            stop = True
            out[k] = False
        else:
            out[k] = True
    return out


def spearman_perm(x, y, greater: bool) -> tuple[float, float]:
    """Spearman's correlation and its one-sided permutation p-value (``greater``: positive is the
    registered direction), the scores of ``y`` permuted across pairs (§5.3 (b), §5.4)."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    r = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(SEED)
    sims = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(MC // 20)])
    k = (sims >= r - 1e-12) if greater else (sims <= r + 1e-12)
    return r, float((k.sum() + 1) / (len(sims) + 1))


# -- H2 (§5.2) ------------------------------------------------------------------------------------
def h2_condition(method, cooccurrence, scrambled=None, margin_points: float = 20.0) -> Result:
    """H2 in one condition: the paired test against the co-occurrence control (same pairs) and, in
    grid-video conditions, the two-sample test against the scrambled-world control's pairs, each
    with the 20-point margin. Returns the larger p-value (both must pass) for the Holm family."""
    m = margin_points / 100
    p1 = paired_sign_flip(np.asarray(method) - np.asarray(cooccurrence), m)
    p2 = two_sample(method, scrambled, m) if scrambled is not None else 0.0
    return Result(float(np.mean(method)), (p1, p2), max(p1, p2))


def h2(conditions: dict) -> dict:
    """H2 across the 15 conditions: {name: holds}, Holm-corrected over each condition's larger
    p-value (both comparisons must pass)."""
    return holm({k: r.decision for k, r in conditions.items()})


def h2_secondary(learned, lookup) -> Result:
    """What the learned world model adds: paired, one-sided, no margin (ladder level 1)."""
    p = paired_sign_flip(np.asarray(learned) - np.asarray(lookup), 0.0)
    return Result(float(np.mean(np.asarray(learned) - np.asarray(lookup))), p, p <= ALPHA)


# -- H3 (§5.3) ------------------------------------------------------------------------------------
def clopper_pearson(k: int, n: int, conf: float = 0.90) -> tuple[float, float]:
    a = (1 - conf) / 2
    lo = stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def h3a_symmetry(swaps: int, n: int, lo: float = 0.35, hi: float = 0.65) -> Result:
    """One exact symmetry's swap rate: two one-sided exact binomial tests against 35% and 65%
    (equivalence: both reject, i.e. the 90% Clopper-Pearson interval inside the bounds); and the
    two-sided test of 50%. Decision: "equivalent", "contradicted" (two-sided rejects, equivalence
    fails) or "inconclusive"."""
    p_lo = float(stats.binom.sf(swaps - 1, n, lo))  # H0: rate <= 35%
    p_hi = float(stats.binom.cdf(swaps, n, hi))  # H0: rate >= 65%
    p_two = float(stats.binomtest(swaps, n, 0.5).pvalue)
    eq = p_lo <= ALPHA and p_hi <= ALPHA
    dec = "equivalent" if eq else ("contradicted" if p_two <= ALPHA else "inconclusive")
    ci = clopper_pearson(swaps, n)
    return Result(swaps / n, (p_lo, p_hi, p_two), dec, f"90% CI {ci[0]:.3f}-{ci[1]:.3f}")


def h3a(symmetries: dict) -> Result:
    """(a) holds only if every symmetry shows equivalence (an intersection-union test)."""
    res = {k: h3a_symmetry(*v) for k, v in symmetries.items()}
    ok = all(r.decision == "equivalent" for r in res.values())
    return Result(len(res), tuple(r.p[0] for r in res.values()), ok, str(res))


def h3a_within(shares, threshold: float = 0.95, need: float = 0.90) -> Result:
    """Within pairs: a pair passes if at least 95% of its scored episodes take one naming; the
    prediction holds if at least 90% of the counted pairs pass."""
    s = np.asarray(shares, float)
    passing = np.maximum(s, 1 - s) >= threshold
    return Result(float(passing.mean()), 1.0, bool(passing.mean() >= need))


def h3a_tie(diffs, bound: float) -> Result:
    """An equivalence test of score differences (nats per sentence) against ±``bound``: two
    one-sided sign-flip tests; "equivalent" when both reject, "contradicted" when the mean is shown
    to lie beyond either bound, otherwise "inconclusive". Not a registered test: the drafts
    register (a2) as a measurement of the method's resolution, reported descriptively, because an
    exact symmetry's score difference is centred on zero by design (decision 63)."""
    d = np.asarray(diffs, float)
    p_low = paired_sign_flip(d, -bound)  # H0: mean <= -bound
    p_high = paired_sign_flip(-d, -bound)  # H0: mean >= +bound
    p_above = paired_sign_flip(d, bound)  # H0: mean <= +bound
    p_below = paired_sign_flip(-d, bound)  # H0: mean >= -bound
    if p_low <= ALPHA and p_high <= ALPHA:
        dec = "equivalent"
    elif p_above <= ALPHA or p_below <= ALPHA:
        dec = "contradicted"
    else:
        dec = "inconclusive"
    return Result(float(d.mean()), (p_low, p_high, p_above, p_below), dec)


def _within_pairs(violation, within, violation_within):
    """The within-pair measure's own pairs (every pair of the conditions, counted or not), less
    those with no informative sentences (NaN), which are left out and reported."""
    v = np.asarray(violation if violation_within is None else violation_within, float)
    w = np.asarray(within, float)
    ok = ~np.isnan(w)
    return v[ok], w[ok]


def h3b_graded(violation, across, within, violation_within=None) -> Result:
    """(b) graded confusion: Spearman's correlation of violation rate with confusion, one-sided in
    the registered direction (confusion falls as the violation rate rises), across pairs (counted
    pairs, with ``violation``) and within pairs (every pair, with ``violation_within``), Holm across
    the two; supported if either rejects."""
    r1, p1 = spearman_perm(violation, across, greater=False)
    r2, p2 = spearman_perm(*_within_pairs(violation, within, violation_within), greater=False)
    rej = holm({"across": p1, "within": p2})
    return Result(r1, (p1, p2), rej["across"] or rej["within"], f"within r={r2:.3f}")


def h3b_opposite(violation, across, within, violation_within=None) -> Result:
    """(b) contradicted: the same tests one-sided in the opposite direction (confusion rises with
    the violation rate), Holm across the two; True if either rejects."""
    _, p1 = spearman_perm(violation, across, greater=True)
    _, p2 = spearman_perm(*_within_pairs(violation, within, violation_within), greater=True)
    rej = holm({"across": p1, "within": p2})
    return Result(0.0, (p1, p2), rej["across"] or rej["within"], "contradicts (b) if True")


def _logit(y, X):
    import statsmodels.api as sm

    try:
        f = sm.Logit(y, X).fit(disp=0, maxiter=200)
        if not f.mle_retvals.get("converged", True):
            raise RuntimeError("no convergence")
        if np.abs(np.asarray(f.params)).max() > 10:  # quasi-separation: a coefficient blows up
            raise RuntimeError("separation")
        return f.llf, False
    except Exception:  # noqa: BLE001 (separation: Firth's penalised likelihood, §5.3 (b))
        return _firth_llf(y, X), True


def _firth_llf(y, X, iters: int = 100):
    """Firth-penalised logistic regression's log-likelihood (Jeffreys prior), by Newton steps."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        info = X.T @ (W[:, None] * X)
        inv = np.linalg.pinv(info)
        h = W * np.einsum("ij,jk,ik->i", X, inv, X)
        step = inv @ (X.T @ (y - p + h * (0.5 - p)))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    W = p * (1 - p)
    logdet = np.linalg.slogdet(X.T @ (W[:, None] * X))[1]
    return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum() + 0.5 * logdet)


def h3b_one_curve(kinds, violation, confused) -> Result:
    """(b) one curve: a logistic regression of across-pair confusion on the log violation rate
    against one with a separate intercept per kind of breaking, a likelihood-ratio test on (kinds
    - 1) degrees of freedom; contradicted if it rejects. Firth's penalised likelihood for both fits
    if either fails to converge."""
    y = np.asarray(confused, float)
    lv = np.log(np.asarray(violation, float))
    ks = sorted(set(kinds))
    X0 = np.column_stack([np.ones_like(lv), lv])
    X1 = np.column_stack([X0] + [(np.asarray(kinds) == k).astype(float) for k in ks[1:]])
    ll0, f0 = _logit(y, X0)
    ll1, f1 = _logit(y, X1)
    if f0 != f1:  # one fit needed Firth: use it for both
        ll0, ll1 = _firth_llf(y, X0), _firth_llf(y, X1)
    lr = 2 * (ll1 - ll0)
    p = float(stats.chi2.sf(lr, len(ks) - 1))
    return Result(lr, p, p > ALPHA, "contradicted if decision is False")


def h3c(swaps: int, n: int) -> Result:
    """(c) above the registered threshold, the agent swap rate falls below 50%: one-sided exact
    binomial test."""
    p = float(stats.binom.cdf(swaps, n, 0.5))
    return Result(swaps / n, p, p <= ALPHA)


def noise_floor(confused: int, total: int) -> float:
    """(d) the floor: the upper 95% Clopper-Pearson bound of the pooled confusion rate of every
    same-kind entity pair of infinite symmetry cost in the noise-floor world (its finite-cost
    exchanges are reported beside (b), not pooled; decision 63)."""
    return clopper_pearson(confused, total, conf=0.90)[1]


def h3d(unpredicted: dict, n_pairs: int, floor: float) -> Result:
    """(d) nothing else is confused: each unpredicted entity pair's confusion count (of
    ``n_pairs`` pairs) against the floor, one-sided exact binomial, Holm across the entity pairs;
    contradicted if any rejects."""
    ps = {k: float(stats.binom.sf(c - 1, n_pairs, floor)) for k, c in unpredicted.items()}
    rej = holm(ps) if ps else {}
    return Result(float(len(rej)), tuple(ps.values()), not any(rej.values()),
                  "contradicted if decision is False")  # fmt: skip


def h3d_all(conditions: dict, floor: float) -> Result:
    """(d) as registered: every unpredicted entity pair in every condition of H3 (a)-(c) in which
    H2 holds, tested against the floor, Holm-corrected together across all of them.
    ``conditions``: {condition: (unpredicted {entity pair: confused count}, n_pairs)}."""
    ps = {
        (c, k): float(stats.binom.sf(n - 1, n_pairs, floor))
        for c, (unpredicted, n_pairs) in conditions.items()
        for k, n in unpredicted.items()
    }
    rej = holm(ps) if ps else {}
    hits = [k for k, r in rej.items() if r]
    return Result(float(len(ps)), tuple(ps.values()), not hits, f"rejected: {hits}")


# -- H1 (§5.1) ------------------------------------------------------------------------------------
H1_MARGIN = 0.10  # the minimum difference, 10 points


def h1_probes(base: dict, grammar: dict, margin: float = H1_MARGIN) -> Result:
    """State probes: for each fact, the base world's probe accuracies (one per pair) against the
    grammar-only control's, a one-sided two-sample permutation test of the difference less the
    margin; the criterion holds only if every fact passes (an intersection-union test, so no
    correction)."""
    ps = {f: two_sample(base[f], grammar[f], margin) for f in base}
    ok = all(p <= ALPHA for p in ps.values())
    return Result(
        float(len(ps)),
        tuple(ps.values()),
        ok,
        f"failing: {[f for f, p in ps.items() if p > ALPHA]}",
    )


def h1_scrambled(base, scrambled, margin: float = H1_MARGIN) -> Result:
    """The consequence gain or the continuation rate, base against the scrambled-world control:
    one-sided two-sample permutation test of the difference less the margin."""
    p = two_sample(base, scrambled, margin)
    return Result(float(np.mean(base) - np.mean(scrambled)), p, p <= ALPHA)


def h1(probes: Result, consequence: Result, continuation: Result) -> str:
    """§1.2: supported if every state probe passes and at least one scrambled-world measure
    passes; falsified if a state probe fails or both scrambled-world measures fail."""
    if not probes.decision or not (consequence.decision or continuation.decision):
        return "falsified"
    return "supported"


# -- H4 (§5.4) ------------------------------------------------------------------------------------
def h4_graceful(identical, levels: dict) -> dict:
    """Graceful degradation: at each divergent level, shared-fact accuracy at least half the
    identical-world accuracy (one-sided two-sample tests of the level against half the identical
    accuracies, Holm across the levels); collapse at level 2 if the opposite test rejects.
    ``identical``: the identical-world pairs' accuracies rescored on each level's shared facts and
    symmetries, as {level: accuracies} (the registered form), or one list used for every level."""

    def half(k):
        ident = identical[k] if isinstance(identical, dict) else identical
        return 0.5 * np.asarray(ident, float)

    ps = {k: two_sample(v, half(k), 0.0) for k, v in levels.items()}
    rej = holm(ps)
    out = {"supported": all(rej.values()), "p": ps}
    first = sorted(levels)[0]
    out["collapse_at_first"] = two_sample(half(first), levels[first], 0.0) <= ALPHA
    return out


def h4_richness(smaller, base, richer, margin_points: float = 10.0) -> dict:
    """Richness: supported if the richer world's mean per-fact accuracy is no more than 10 points
    below the smaller world's (one-sided two-sample test against -10 points); contradicted if
    Spearman's correlation of level with accuracy is negative (one-sided) and the richer mean is
    more than 10 points below the smaller."""
    m = margin_points / 100
    p = two_sample(richer, smaller, -m)
    level = [0] * len(smaller) + [1] * len(base) + [2] * len(richer)
    acc = list(smaller) + list(base) + list(richer)
    r, pr = spearman_perm(level, acc, greater=False)
    worse = np.mean(richer) < np.mean(smaller) - m
    return {"supported": p <= ALPHA, "p": p, "contradicted": pr <= ALPHA and bool(worse),
            "spearman": r, "p_spearman": pr}  # fmt: skip
