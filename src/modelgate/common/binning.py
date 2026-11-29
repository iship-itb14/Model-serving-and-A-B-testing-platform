"""Feature-distribution summaries shared by baseline creation and the drift job.

Kept numpy-only (no SciPy) so the management API image stays small. Both sides MUST use these
functions so that training baselines and live data are binned identically.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np

from modelgate.common.schemas import normalize_label

MISSING = "__missing__"
OTHER = "__other__"  # live categories never seen in training


def category_key(value: Any) -> str:
    """Canonical category string, so that 1, 1.0 and "1" from different clients compare equal."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    try:
        return normalize_label(value)
    except ValueError:
        return MISSING


def to_float_array(values: Iterable[Any]) -> np.ndarray:
    """Numeric values -> float array with non-numeric / missing entries removed."""
    out = []
    for v in values:
        if isinstance(v, bool) or (isinstance(v, int | float) and math.isfinite(float(v))):
            out.append(float(v))
        elif isinstance(v, str):
            try:
                f = float(v)
            except ValueError:
                continue
            if math.isfinite(f):
                out.append(f)
        elif hasattr(v, "item"):  # numpy scalar
            f = float(v.item())
            if math.isfinite(f):
                out.append(f)
    return np.asarray(out, dtype=float)


def quantile_edges(x: np.ndarray, n_bins: int) -> list[float]:
    """Interior bin edges at training quantiles (deduplicated for discrete-ish features).

    Bins are (-inf, e1], (e1, e2], ..., (ek, inf), so ``len(edges) + 1`` bins in total.
    """
    if x.size == 0:
        return []
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return sorted({float(q) for q in qs})


def bin_counts(x: np.ndarray, edges: list[float]) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges, dtype=float), x, side="left")
    return np.bincount(idx, minlength=len(edges) + 1).astype(float)


def numeric_baseline(values: Iterable[Any], n_bins: int, max_sample: int, seed: int = 0) -> dict[str, Any]:
    x = to_float_array(values)
    if x.size == 0:
        raise ValueError("numeric feature has no finite values")
    edges = quantile_edges(x, n_bins)
    counts = bin_counts(x, edges)
    rng = np.random.default_rng(seed)
    sample = x if x.size <= max_sample else rng.choice(x, size=max_sample, replace=False)
    return {
        "edges": edges,
        "proportions": (counts / counts.sum()).tolist(),
        # A uniform random subsample of training values, used for the two-sample KS test.
        "sample": sorted(float(v) for v in sample),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "min": float(x.min()),
        "max": float(x.max()),
    }


def categorical_baseline(values: Iterable[Any]) -> dict[str, Any]:
    counts = Counter(category_key(v) for v in values)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("categorical feature has no values")
    return {"counts": dict(counts), "proportions": {k: c / total for k, c in counts.items()}}


def infer_kind(values: list[Any], max_categories: int = 10) -> str:
    """'categorical' for strings/bools or numerics with few distinct values; else 'numeric'."""
    non_null = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not non_null:
        return "categorical"
    if any(isinstance(v, str | bool | np.bool_) for v in non_null):
        return "categorical"
    return "categorical" if len({float(v) for v in non_null}) <= max_categories else "numeric"
