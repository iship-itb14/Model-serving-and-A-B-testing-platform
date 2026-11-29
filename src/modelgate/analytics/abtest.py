"""A/B accuracy comparison: Wilson confidence intervals and the two-proportion z-test."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved near 0 and 1, unlike Wald)."""
    if n == 0:
        return (0.0, 1.0)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_proportion_ztest(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Pooled two-sided z-test of H0: p1 == p2. Returns (z, p_value)."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError("both groups need at least one observation")
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:  # both groups all-correct or all-wrong: identical, no evidence of a difference
        return (0.0, 1.0)
    z = (p1 - p2) / se
    return (z, float(2 * norm.sf(abs(z))))


@dataclass(frozen=True)
class ABComparison:
    version_a: str
    version_b: str
    n_a: int
    correct_a: int
    n_b: int
    correct_b: int
    accuracy_a: float | None
    accuracy_b: float | None
    ci_a: tuple[float, float]
    ci_b: tuple[float, float]
    z: float | None
    p_value: float | None
    alpha: float
    significant: bool
    winner: str | None
    verdict: str


def compare(version_a: str, n_a: int, correct_a: int, version_b: str, n_b: int, correct_b: int,
            alpha: float = 0.05, min_samples: int = 100) -> ABComparison:
    acc_a = correct_a / n_a if n_a else None
    acc_b = correct_b / n_b if n_b else None
    ci_a, ci_b = wilson_ci(correct_a, n_a, alpha), wilson_ci(correct_b, n_b, alpha)
    if n_a < min_samples or n_b < min_samples:
        return ABComparison(version_a, version_b, n_a, correct_a, n_b, correct_b, acc_a, acc_b, ci_a, ci_b,
                            None, None, alpha, False, None,
                            f"insufficient data: need >= {min_samples} labeled predictions per version "
                            f"(have {n_a} / {n_b})")
    z, p = two_proportion_ztest(correct_a, n_a, correct_b, n_b)
    significant = p < alpha
    winner = (version_a if z > 0 else version_b) if significant else None
    if significant:
        loser = version_b if winner == version_a else version_a
        verdict = f"{winner} is significantly more accurate than {loser} (p={p:.4g})"
    else:
        leader = version_a if (acc_a or 0) >= (acc_b or 0) else version_b
        verdict = f"no significant difference yet (p={p:.4g}; {leader} leads)"
    return ABComparison(version_a, version_b, n_a, correct_a, n_b, correct_b, acc_a, acc_b, ci_a, ci_b,
                        z, p, alpha, significant, winner, verdict)


def required_sample_size(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-arm n for a two-sided two-proportion z-test to detect p1 vs p2 (equal arms).

    Standard normal-approximation formula:
        n = (z_{1-a/2} * sqrt(2 * pbar * (1 - pbar)) + z_{power} * sqrt(p1 q1 + p2 q2))^2 / (p1 - p2)^2
    Use it to size an experiment *before* running it; an underpowered test that reports
    "no significant difference" is not evidence that the versions are equally good.
    """
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    pbar = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    num = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil(num**2 / (p1 - p2) ** 2)
