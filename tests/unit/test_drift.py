import math

import numpy as np
import pytest
from scipy import stats

from modelgate.analytics.drift import FeatureDrift, categorical_drift, decide, numeric_drift, psi
from modelgate.common.binning import (
    OTHER,
    bin_counts,
    categorical_baseline,
    category_key,
    infer_kind,
    numeric_baseline,
    quantile_edges,
)


def test_psi_identical_is_zero():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    assert psi(p, p) == pytest.approx(0.0, abs=1e-12)


def test_psi_hand_computed():
    e = np.array([0.5, 0.5])
    a = np.array([0.7, 0.3])
    expected = (0.7 - 0.5) * math.log(0.7 / 0.5) + (0.3 - 0.5) * math.log(0.3 / 0.5)
    assert psi(e, a) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.1695, abs=1e-4)


def test_quantile_bins_are_right_closed_and_cover_everything():
    edges = [1.0, 2.0]
    counts = bin_counts(np.array([-5, 1.0, 1.5, 2.0, 2.0001, 99]), edges)
    assert counts.tolist() == [2, 2, 2]  # (-inf,1], (1,2], (2,inf)


def test_quantile_edges_deduplicate_discrete_features():
    x = np.array([0, 0, 0, 0, 1, 1, 1, 2] * 10, dtype=float)
    edges = quantile_edges(x, 10)
    assert edges == sorted(set(edges))
    assert bin_counts(x, edges).sum() == x.size


def test_numeric_baseline_proportions_sum_to_one_and_sample_capped():
    x = np.random.default_rng(0).normal(size=20_000)
    b = numeric_baseline(x, n_bins=10, max_sample=5000)
    assert sum(b["proportions"]) == pytest.approx(1.0)
    assert len(b["sample"]) == 5000
    assert b["proportions"] == pytest.approx([0.1] * 10, abs=1e-3)


def _numeric_case(shift: float, n: int = 1000, seed: int = 1) -> FeatureDrift:
    rng = np.random.default_rng(seed)
    train = rng.normal(70, 30, 5000)
    base = numeric_baseline(train, 10, 5000)
    live = rng.normal(70, 30, n) * shift
    return numeric_drift("MonthlyCharges", base, 5000, live)


def test_numeric_no_drift_on_same_distribution():
    r = decide([_numeric_case(1.0)], alpha=0.01, psi_threshold=0.2)[0]
    assert not r.drifted
    assert r.psi < 0.05
    assert r.p_value > 0.01


def test_numeric_drift_detected_on_30pct_increase():
    r = decide([_numeric_case(1.3)], alpha=0.01, psi_threshold=0.2)[0]
    assert r.drifted
    assert r.psi > 0.2
    assert r.p_value < 1e-10


def test_numeric_ks_matches_scipy():
    rng = np.random.default_rng(3)
    train, live = rng.normal(size=3000), rng.normal(0.2, 1, size=700)
    base = numeric_baseline(train, 10, 10_000)
    r = numeric_drift("f", base, 3000, live)
    ref = stats.ks_2samp(live, train)
    assert r.statistic == pytest.approx(ref.statistic)
    assert r.p_value == pytest.approx(ref.pvalue)


def test_categorical_chi_square_hand_check():
    base = categorical_baseline(["a"] * 600 + ["b"] * 400)
    live = ["a"] * 50 + ["b"] * 50
    r = categorical_drift("f", base, 1000, live)
    # expected with +0.5 smoothing over [a, b, OTHER]: (600.5, 400.5, 0.5) / 1001.5
    exp = np.array([600.5, 400.5, 0.5]) / 1001.5 * 100
    ref = stats.chisquare([50, 50, 0], exp)
    assert r.statistic == pytest.approx(ref.statistic)
    assert r.p_value == pytest.approx(ref.pvalue)


def test_categorical_unseen_categories_pool_into_other():
    base = categorical_baseline(["a"] * 500 + ["b"] * 500)
    r = categorical_drift("f", base, 1000, ["c"] * 300 + ["a"] * 100 + ["b"] * 100)
    assert decide([r], 0.01, 0.2)[0].drifted
    assert OTHER == "__other__"


def test_categorical_no_drift_same_mix():
    rng = np.random.default_rng(5)
    base = categorical_baseline(rng.choice(["x", "y", "z"], p=[.5, .3, .2], size=5000))
    live = rng.choice(["x", "y", "z"], p=[.5, .3, .2], size=1000)
    assert not decide([categorical_drift("f", base, 5000, live)], 0.01, 0.2)[0].drifted


def test_decide_requires_effect_size_for_significance():
    tiny = FeatureDrift("f", "numeric", "ks", 0.05, 1e-6, 0.05, 10_000, 5000)  # significant, tiny effect
    moderate = FeatureDrift("g", "numeric", "ks", 0.1, 1e-6, 0.15, 10_000, 5000)
    big_noisy = FeatureDrift("h", "numeric", "ks", 0.1, 0.5, 0.25, 50, 5000)
    out = {r.feature: r.drifted for r in decide([tiny, moderate, big_noisy], 0.01, 0.2)}
    assert out == {"f": False, "g": True, "h": True}


def test_category_key_equates_representations():
    assert category_key(1) == category_key(1.0) == category_key("1") == "1"
    assert category_key(None) == category_key(float("nan")) == "__missing__"


def test_infer_kind():
    assert infer_kind(["Yes", "No"]) == "categorical"
    assert infer_kind([0, 1, 0, 1]) == "categorical"
    assert infer_kind(list(range(100))) == "numeric"
    assert infer_kind([1.5 * i for i in range(50)]) == "numeric"
