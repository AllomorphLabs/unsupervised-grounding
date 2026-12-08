"""The registered tests (``grounding.analysis.registered``) on simulated data with known answers.
Needs the ``analysis`` dependency group (scipy, statsmodels)."""

import numpy as np
import pytest

R = pytest.importorskip("grounding.analysis.registered")


def test_paired_test_reaches_its_smallest_p_with_ten_clear_pairs():
    assert R.paired_sign_flip(np.full(10, 0.5), margin=0.2) == pytest.approx(1 / 1024)
    assert R.paired_sign_flip(np.full(10, 0.1), margin=0.2) > 0.5  # inside the margin: no


def test_two_sample_test_separates_clear_differences_only():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.8, 0.02, 10), rng.normal(0.3, 0.02, 10)
    assert R.two_sample(a, b, 0.2) < 0.001
    assert R.two_sample(a, b, 0.6) > 0.5  # the difference (0.5) is below the delta


def test_holm():
    assert R.holm({"a": 0.001, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}
    assert R.holm({"a": 0.001, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}


def test_h2_needs_both_comparisons_and_the_margin():
    meth, cooc, scr = np.full(10, 0.8), np.full(10, 0.01), np.full(10, 0.05)
    r = R.h2_condition(meth, cooc, scr)
    assert max(r.p) <= 1 / 1024 + 1e-9
    weak = R.h2_condition(np.full(10, 0.15), cooc, scr)  # beats both, but by under 20 points
    assert weak.decision > 0.05
    assert R.h2({"x": r, "y": weak}) == {"x": True, "y": False}


def test_h3a_equivalence_and_contradiction():
    assert R.h3a_symmetry(66, 132).decision == "equivalent"
    assert R.h3a_symmetry(100, 132).decision == "contradicted"
    assert R.h3a_symmetry(5, 10).decision == "inconclusive"  # ten pairs can't show equivalence
    assert R.h3a({"agents": (66, 132), "places": (64, 132), "objects": (70, 132)}).decision


def test_h3a_within_pair_rule():
    assert R.h3a_within([1.0] * 19 + [0.6]).decision  # 95% of pairs pass
    assert not R.h3a_within([1.0] * 17 + [0.6] * 3).decision


def test_h3a_tie_equivalence():
    rng = np.random.default_rng(1)
    assert R.h3a_tie(rng.normal(0.0, 0.005, 20), bound=0.01).decision == "equivalent"
    assert R.h3a_tie(rng.normal(0.5, 0.05, 20), bound=0.01).decision == "contradicted"
    assert R.h3a_tie(rng.normal(-0.5, 0.05, 20), bound=0.01).decision == "contradicted"
    assert R.h3a_tie(rng.normal(0.0, 0.5, 6), bound=0.01).decision == "inconclusive"


def test_h3b_graded_and_one_curve():
    rng = np.random.default_rng(2)
    kinds = np.repeat(["ladder", "flow", "objects", "interventions"], 45)
    v = np.tile(np.geomspace(0.01, 0.2, 9).repeat(5), 4)
    p = 0.5 / (1 + np.exp(1.4 * (np.log(v) - np.log(0.05))))
    y = (rng.random(len(v)) < p).astype(float)
    within = p + rng.normal(0, 0.02, len(v))
    assert R.h3b_graded(v, y, within).decision
    assert R.h3b_one_curve(kinds, v, y).decision  # one curve: not rejected
    y2 = y.copy()
    y2[kinds == "objects"] = 1.0  # the object ladder always confused, whatever its violation rate
    assert not R.h3b_one_curve(kinds, v, y2).decision  # one kind far off the curve: rejected
    assert not R.h3b_opposite(v, y, within).decision  # graded the registered way: not contradicted
    assert R.h3b_opposite(v, 1 - y, 1 - within).decision  # graded the other way: contradicted


def test_h3c_and_h3d():
    assert R.h3c(0, 10).p == pytest.approx(1 / 1024)
    assert R.h3c(0, 10).decision and not R.h3c(4, 10).decision
    floor = R.noise_floor(1, 240)
    assert 0.004 < floor < 0.03
    assert R.h3d({"jar-pear": 0, "bead-pin": 1}, 10, floor).decision
    assert not R.h3d({"jar-pear": 6}, 10, floor).decision
    clean = {"ladder-1": ({"jar-pear": 0}, 15), "noise": ({"bead-pin": 1}, 10)}
    assert R.h3d_all(clean, floor).decision
    hit = {"ladder-1": ({"jar-pear": 0}, 15), "objects-2": ({"jar-bead": 7}, 15)}
    assert not R.h3d_all(hit, floor).decision


def test_h4_graceful_and_richness():
    ident = np.full(10, 0.8)
    good = {2: np.full(10, 0.7), 3: np.full(10, 0.65), 4: np.full(10, 0.6)}
    assert R.h4_graceful(ident, good)["supported"]
    bad = {2: np.full(10, 0.1), 3: np.full(10, 0.65), 4: np.full(10, 0.6)}
    out = R.h4_graceful(ident, bad)
    assert not out["supported"] and out["collapse_at_first"]
    # the registered form: identical-world pairs rescored on each level's shared facts
    rescored = {2: np.full(10, 0.85), 3: np.full(10, 0.9), 4: np.full(10, 1.0)}
    assert not R.h4_graceful(rescored, {2: np.full(10, 0.40), 3: np.full(10, 0.65),
                                        4: np.full(10, 0.6)})["supported"]  # fmt: skip
    assert R.h4_graceful(rescored, good)["supported"]
    sm, bs, rc = np.full(10, 0.9), np.full(10, 0.88), np.full(10, 0.86)
    assert R.h4_richness(sm, bs, rc)["supported"]
    worse = R.h4_richness(sm, bs, np.full(10, 0.6))
    assert not worse["supported"] and worse["contradicted"]


def test_h1_probes_need_every_fact_to_pass():
    base = {"A place": np.full(10, 0.95), "A hungry": np.full(10, 0.90)}
    gram = {"A place": np.full(10, 0.40), "A hungry": np.full(10, 0.55)}
    assert R.h1_probes(base, gram).decision
    gram["A hungry"] = np.full(10, 0.85)  # within 10 points: that fact fails, so the criterion
    assert not R.h1_probes(base, gram).decision


def test_h1_overall_rule():
    rng = np.random.default_rng(3)
    probes = R.h1_probes({"f": np.full(10, 0.9)}, {"f": np.full(10, 0.3)})
    good = R.h1_scrambled(0.15 + rng.normal(0, 0.01, 10), rng.normal(0, 0.01, 10))
    bad = R.h1_scrambled(rng.normal(0, 0.01, 10), rng.normal(0, 0.01, 10))
    assert good.decision and not bad.decision
    assert R.h1(probes, good, bad) == "supported"  # one scrambled-world measure is enough
    assert R.h1(probes, bad, bad) == "falsified"


def test_graded_within_pairs_have_their_own_pairs_and_leave_out_empty_ones():
    """(b): the within-pair measure has its own pairs (every pair, counted or not) and drops pairs
    with no informative sentences (NaN) instead of failing (log entry 145)."""
    from grounding.analysis.registered import h3b_graded, h3b_opposite

    rng = np.random.default_rng(0)
    v = np.linspace(0.01, 0.5, 30)
    across = 0.6 - v + rng.normal(0, 0.02, 30)
    v_all = np.linspace(0.01, 0.5, 40)
    within = 0.6 - v_all + rng.normal(0, 0.02, 40)
    within[[3, 17]] = np.nan
    r = h3b_graded(v, across, within, violation_within=v_all)
    assert r.decision and all(np.isfinite(r.p))
    assert not h3b_opposite(v, across, within, violation_within=v_all).decision
