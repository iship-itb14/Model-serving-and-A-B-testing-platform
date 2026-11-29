"""A/B analysis job (Kubernetes CronJob; proposal Flow C step 4).

For each model, joins predictions with feedback labels, computes accuracy per version, and runs a
two-proportion z-test for every pair of live versions. Only predictions made while *both* versions
of a pair were live are counted, so the comparison is not confounded by time (e.g. v1's accuracy
last week vs v2's accuracy today). With more than two versions the per-pair alpha is
Bonferroni-corrected.

Optional automatic rollback (stretch goal): with ``MODELGATE_AUTO_ROLLBACK=true``, when a version that
still receives traffic is significantly worse at the stricter ``rollback_alpha``, all of its traffic is
moved to the better version through the management API.

Run: ``python -m modelgate.analytics.ab_job``
"""

from __future__ import annotations

import itertools
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from psycopg_pool import ConnectionPool

from modelgate.analytics.abtest import ABComparison, compare
from modelgate.common.config import Settings, get_settings
from modelgate.common.db import make_pool, migrate
from modelgate.common.logging import configure_logging

log = logging.getLogger("modelgate.ab")

ROLLBACK_ALPHA = 0.01  # stricter than the reporting alpha: repeated looks inflate false positives

COUNTS_SQL = """
SELECT p.version,
       count(*)                                  AS n,
       count(*) FILTER (WHERE p.prediction = f.label) AS correct
FROM predictions p
JOIN feedback f USING (request_id)
WHERE p.model_name = %s AND p.version = ANY(%s) AND p.created_at >= %s
GROUP BY p.version
"""


def _rollback(s: Settings, model: str, cmp: ABComparison, split: dict[str, int]) -> str | None:
    assert cmp.winner is not None
    loser = cmp.version_b if cmp.winner == cmp.version_a else cmp.version_a
    if split.get(loser, 0) == 0 or cmp.p_value is None or cmp.p_value >= ROLLBACK_ALPHA:
        return None
    new = dict(split)
    new[cmp.winner] = new.get(cmp.winner, 0) + new[loser]
    new[loser] = 0
    resp = httpx.put(f"{s.management_url}/models/{model}/split", json={"weights": new},
                     headers={"x-split-source": "auto-rollback"}, timeout=10)
    resp.raise_for_status()
    log.warning("auto-rollback", extra={"alert": "rollback", "model": model, "from": loser,
                                        "to": cmp.winner, "weights": new, "p_value": cmp.p_value})
    return f"rollback: moved {split[loser]}% from {loser} to {cmp.winner}"


def run_ab(pool: ConnectionPool, s: Settings, now: datetime | None = None) -> list[dict[str, Any]]:
    run_id = uuid.uuid4()
    now = now or datetime.now(UTC)
    out: list[dict[str, Any]] = []
    with pool.connection() as conn:
        live = conn.execute(
            "SELECT name, version, live_at FROM models WHERE status = 'live' ORDER BY name, version").fetchall()
        by_model: dict[str, dict[str, datetime]] = {}
        for r in live:
            by_model.setdefault(r["name"], {})[r["version"]] = r["live_at"]
        for model, versions in by_model.items():
            pairs = list(itertools.combinations(sorted(versions), 2))
            if not pairs:
                continue
            alpha = s.ab_alpha / len(pairs)
            split_row = conn.execute(
                "SELECT weights FROM split_changes WHERE model_name = %s ORDER BY id DESC LIMIT 1",
                (model,)).fetchone()
            split = {k: int(v) for k, v in (split_row["weights"] if split_row else {}).items()}
            for a, b in pairs:
                since = max(versions[a], versions[b])
                counts = {r["version"]: r for r in conn.execute(COUNTS_SQL, (model, [a, b], since)).fetchall()}
                ca, cb = counts.get(a, {"n": 0, "correct": 0}), counts.get(b, {"n": 0, "correct": 0})
                cmp = compare(a, ca["n"], ca["correct"], b, cb["n"], cb["correct"],
                              alpha=alpha, min_samples=s.ab_min_samples_per_arm)
                action = None
                if s.auto_rollback and cmp.significant:
                    try:
                        action = _rollback(s, model, cmp, split)
                        if action:  # keep our view of the split current for the next pair
                            split_row = conn.execute(
                                "SELECT weights FROM split_changes WHERE model_name = %s ORDER BY id DESC LIMIT 1",
                                (model,)).fetchone()
                            split = {k: int(v) for k, v in split_row["weights"].items()}
                    except httpx.HTTPError as exc:
                        log.error("auto-rollback failed", extra={"model": model, "error": str(exc)})
                        action = f"rollback failed: {exc}"
                with conn.transaction():
                    conn.execute(
                        """INSERT INTO ab_results (run_id, run_at, model_name, version_a, version_b, n_a, correct_a,
                               n_b, correct_b, accuracy_a, accuracy_b, ci_low_a, ci_high_a, ci_low_b, ci_high_b,
                               z_stat, p_value, alpha, significant, winner, verdict, action)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (run_id, now, model, a, b, cmp.n_a, cmp.correct_a, cmp.n_b, cmp.correct_b,
                         cmp.accuracy_a, cmp.accuracy_b, cmp.ci_a[0], cmp.ci_a[1], cmp.ci_b[0], cmp.ci_b[1],
                         cmp.z, cmp.p_value, cmp.alpha, cmp.significant, cmp.winner, cmp.verdict, action))
                result = {"model": model, "a": a, "b": b, "n_a": cmp.n_a, "n_b": cmp.n_b,
                          "accuracy_a": cmp.accuracy_a, "accuracy_b": cmp.accuracy_b, "p_value": cmp.p_value,
                          "winner": cmp.winner, "verdict": cmp.verdict, "action": action}
                log.info("ab result", extra=result)
                out.append(result)
    return out


def main() -> None:
    s = get_settings()
    configure_logging("ab-job", s.log_level)
    migrate(s.database_url)
    pool = make_pool(s.database_url, 1, 2)
    try:
        run_ab(pool, s)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
