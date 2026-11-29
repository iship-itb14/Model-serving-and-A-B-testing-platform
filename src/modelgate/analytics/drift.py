"""Data-drift statistics: KS (numeric), chi-square (categorical), PSI (both).

Decision rule (per feature)
---------------------------
With thousands of live rows, KS / chi-square p-values flag even practically irrelevant shifts, and
testing ~20 features every few minutes multiplies false alarms. So a feature is flagged as drifted if

* PSI >= ``psi_threshold`` (default 0.2, the conventional "significant shift" level), OR
* the test's p-value < ``alpha / n_features`` (Bonferroni across the features of one run) AND
  PSI >= 0.1 (at least a "moderate" shift in magnitude).

This needs both statistical evidence and a non-trivial effect size, except for shifts so large
(PSI >= 0.2) that they matter regardless.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from modelgate.common.binning import OTHER, bin_counts, category_key, to_float_array

PSI_EPS = 1e-4
MODERATE_PSI = 0.1


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    kind: str
    test: str
    statistic: float
    p_value: float
    psi: float
    n_recent: int
    n_baseline: int
    drifted: bool = False


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = PSI_EPS) -> float:
    """Population Stability Index between two discrete distributions (proportions)."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_drift(feature: str, baseline: dict[str, Any], n_baseline: int, values: Iterable[Any]) -> FeatureDrift:
    x = to_float_array(values)
    ref = np.asarray(baseline["sample"], dtype=float)
    ks = stats.ks_2samp(x, ref, alternative="two-sided", method="auto")
    counts = bin_counts(x, baseline["edges"])
    value = psi(np.asarray(baseline["proportions"]), counts / max(counts.sum(), 1))
    return FeatureDrift(feature, "numeric", "ks", float(ks.statistic), float(ks.pvalue), value,
                        int(x.size), n_baseline)


def categorical_drift(feature: str, baseline: dict[str, Any], n_baseline: int,
                      values: Iterable[Any]) -> FeatureDrift:
    base_counts: dict[str, float] = {k: float(v) for k, v in baseline["counts"].items()}
    known = sorted(base_counts)
    recent = Counter(category_key(v) for v in values)
    cats = [*known, OTHER]  # categories never seen in training are pooled into OTHER
    obs = np.array([recent.get(c, 0) for c in known] + [sum(v for k, v in recent.items() if k not in base_counts)],
                   dtype=float)
    n = obs.sum()
    # Additive (0.5) smoothing so unseen/rare categories have non-zero expected counts.
    exp_counts = np.array([base_counts.get(c, 0.0) for c in cats]) + 0.5
    exp_props = exp_counts / exp_counts.sum()
    if n == 0:
        return FeatureDrift(feature, "categorical", "chi2", 0.0, 1.0, 0.0, 0, n_baseline)
    chi = stats.chisquare(f_obs=obs, f_exp=exp_props * n)
    value = psi(exp_props, obs / n)
    return FeatureDrift(feature, "categorical", "chi2", float(chi.statistic), float(chi.pvalue), value,
                        int(n), n_baseline)


def decide(results: list[FeatureDrift], alpha: float, psi_threshold: float) -> list[FeatureDrift]:
    """Apply the decision rule from the module docstring to one run's features."""
    if not results:
        return []
    alpha_feature = alpha / len(results)
    out = []
    for r in results:
        drifted = r.psi >= psi_threshold or (r.p_value < alpha_feature and r.psi >= MODERATE_PSI)
        out.append(FeatureDrift(**{**r.__dict__, "drifted": bool(drifted)}))
    return out
