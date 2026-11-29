"""Drift job (Kubernetes CronJob, every few minutes; proposal Flow C step 3).

For each live model version, compares the inputs the model received in the last
``drift_window_minutes`` against that version's training baseline and writes one ``drift_reports``
row per feature. All versions of a model receive the same input stream (traffic is split at random),
so recent inputs are taken across the model's versions and compared to each version's own baseline.

Run: ``python -m modelgate.analytics.drift_job``
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from psycopg_pool import ConnectionPool

from modelgate.analytics.drift import FeatureDrift, categorical_drift, decide, numeric_drift
from modelgate.common.config import Settings, get_settings
from modelgate.common.db import make_pool, migrate
from modelgate.common.logging import configure_logging

log = logging.getLogger("modelgate.drift")


def _features_for_version(
    rows: list[dict[str, Any]], baselines: list[dict[str, Any]]
) -> list[FeatureDrift]:
    results = []
    for b in baselines:
        f = b["feature"]
        values = [r["features"].get(f) for r in rows if f in r["features"]]
        if b["kind"] == "numeric":
            results.append(numeric_drift(f, b["baseline"], b["n"], values))
        else:
            results.append(categorical_drift(f, b["baseline"], b["n"], values))
    return results


def run_drift(pool: ConnectionPool, s: Settings, now: datetime | None = None,
              window_start: datetime | None = None) -> dict[str, Any]:
    """``window_start`` overrides ``now - drift_window_minutes`` (used by tests and backfills)."""
    run_id = uuid.uuid4()
    now = now or datetime.now(UTC)
    start = window_start or (now - timedelta(minutes=s.drift_window_minutes))
    summary: dict[str, Any] = {"run_id": str(run_id), "checked": [], "skipped": [], "alerts": []}
    with pool.connection() as conn:
        live = conn.execute(
            "SELECT name, version FROM models WHERE status = 'live' ORDER BY name, version").fetchall()
        by_model: dict[str, list[str]] = {}
        for r in live:
            by_model.setdefault(r["name"], []).append(r["version"])
        for model, versions in by_model.items():
            rows = conn.execute(
                "SELECT features FROM predictions WHERE model_name = %s AND created_at > %s AND created_at <= %s",
                (model, start, now)).fetchall()
            if len(rows) < s.drift_min_samples:
                summary["skipped"].append({"model": model, "n": len(rows)})
                log.info("drift: not enough recent data", extra={"model": model, "n": len(rows),
                                                                 "min": s.drift_min_samples})
                continue
            for version in versions:
                baselines = conn.execute(
                    "SELECT feature, kind, n, baseline FROM training_baselines "
                    "WHERE model_name = %s AND version = %s ORDER BY feature", (model, version)).fetchall()
                if not baselines:
                    continue
                results = decide(_features_for_version(rows, baselines), s.drift_alpha, s.drift_psi_threshold)
                with conn.transaction(), conn.cursor() as cur:
                    cur.executemany(
                        """INSERT INTO drift_reports (run_id, run_at, model_name, version, feature, kind, test,
                               statistic, p_value, psi, drifted, n_recent, n_baseline, window_start, window_end)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        [(run_id, now, model, version, r.feature, r.kind, r.test, r.statistic, r.p_value,
                          r.psi, r.drifted, r.n_recent, r.n_baseline, start, now) for r in results])
                drifted = [r.feature for r in results if r.drifted]
                summary["checked"].append({"model": model, "version": version, "n": len(rows),
                                           "drifted": drifted})
                if drifted:
                    summary["alerts"].append({"model": model, "version": version, "features": drifted})
                    # Structured WARNING: a Cloud Logging log-based alert can page on this.
                    log.warning("drift alert", extra={"alert": "drift", "model": model, "version": version,
                                                      "features": drifted, "n_recent": len(rows)})
    return summary


def main() -> None:
    s = get_settings()
    configure_logging("drift-job", s.log_level)
    migrate(s.database_url)
    pool = make_pool(s.database_url, 1, 2)
    try:
        summary = run_drift(pool, s)
        log.info("drift run complete", extra={"summary": summary})
    finally:
        pool.close()


if __name__ == "__main__":
    main()
