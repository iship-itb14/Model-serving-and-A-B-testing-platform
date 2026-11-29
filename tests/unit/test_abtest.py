import math

import pytest
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from modelgate.analytics.abtest import compare, two_proportion_ztest, wilson_ci


def test_ztest_hand_computed_example():
    # p1 = 850/1000 = .85, p2 = 800/1000 = .80, pooled = .825
    # se = sqrt(.825 * .175 * (1/1000 + 1/1000)) = sqrt(.000288750) = 0.0169926...
    # z = .05 / 0.0169926 = 2.94245...
    z, p = two_proportion_ztest(850, 1000, 800, 1000)
    assert z == pytest.approx(0.05 / math.sqrt(0.825 * 0.175 * 0.002), rel=1e-12)
    assert z == pytest.approx(2.94245, abs=1e-4)
    assert p == pytest.approx(0.003257, abs=1e-5)


@pytest.mark.parametrize("k1,n1,k2,n2", [(850, 1000, 800, 1000), (45, 60, 30, 55), (1, 10, 9, 10),
                                         (500, 1000, 500, 1000), (1700, 2100, 1630, 2100)])
def test_ztest_matches_statsmodels(k1, n1, k2, n2):
    z, p = two_proportion_ztest(k1, n1, k2, n2)
    z_ref, p_ref = proportions_ztest([k1, k2], [n1, n2])
    assert z == pytest.approx(z_ref, rel=1e-9, abs=1e-12)
    assert p == pytest.approx(p_ref, rel=1e-9, abs=1e-12)


def test_ztest_degenerate_all_correct():
    assert two_proportion_ztest(100, 100, 50, 50) == (0.0, 1.0)


@pytest.mark.parametrize("k,n", [(0, 10), (10, 10), (37, 120), (1600, 2000)])
def test_wilson_matches_statsmodels(k, n):
    lo, hi = wilson_ci(k, n)
    lo_ref, hi_ref = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert (lo, hi) == (pytest.approx(lo_ref, abs=1e-12), pytest.approx(hi_ref, abs=1e-12))


def test_compare_verdicts():
    sig = compare("v1", 1000, 850, "v2", 1000, 800)
    assert sig.significant and sig.winner == "v1" and "v1 is significantly" in sig.verdict
    rev = compare("v1", 1000, 800, "v2", 1000, 850)
    assert rev.winner == "v2"
    ns = compare("v1", 1000, 805, "v2", 1000, 800)
    assert not ns.significant and ns.winner is None and "v1 leads" in ns.verdict
    small = compare("v1", 20, 20, "v2", 1000, 500, min_samples=100)
    assert small.p_value is None and "insufficient" in small.verdict


def test_required_sample_size_hand_example_and_simulation():
    from modelgate.analytics.abtest import required_sample_size

    # Textbook example: 0.80 vs 0.85, alpha .05, power .80 -> ~903 per arm (Fleiss, no continuity corr.)
    n = required_sample_size(0.80, 0.85, 0.05, 0.80)
    assert 895 <= n <= 910
    # Monte Carlo check that the computed n achieves the requested power.
    import numpy as np

    rng = np.random.default_rng(0)
    n = required_sample_size(0.808, 0.777, 0.05, 0.9)
    hits = 0
    for _ in range(2000):
        k1, k2 = rng.binomial(n, 0.808), rng.binomial(n, 0.777)
        hits += two_proportion_ztest(k1, n, k2, n)[1] < 0.05
    assert abs(hits / 2000 - 0.9) < 0.025
