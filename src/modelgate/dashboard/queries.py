"""SQL for the dashboard, kept separate from the UI so it can be tested against PostgreSQL."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import psycopg
from psycopg.rows import dict_row


def _df(conn: psycopg.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
        cols = [d.name for d in cur.description] if cur.description else []
    return pd.DataFrame(rows, columns=cols)


def models(conn) -> pd.DataFrame:
    return _df(conn, """
        SELECT name, version, format, status, status_detail, endpoint, created_at, live_at,
               EXTRACT(EPOCH FROM (live_at - deploy_requested_at)) AS deploy_seconds
        FROM models ORDER BY name, id""")


def current_split(conn, model: str) -> dict[str, int]:
    df = _df(conn, "SELECT weights FROM split_changes WHERE model_name = %s ORDER BY id DESC LIMIT 1", (model,))
    return {k: int(v) for k, v in df.iloc[0]["weights"].items()} if len(df) else {}


def split_history(conn, model: str) -> pd.DataFrame:
    return _df(conn, """SELECT changed_at, source, weights FROM split_changes
                        WHERE model_name = %s ORDER BY id DESC LIMIT 20""", (model,))


def volume(conn, model: str, since: datetime, bucket: str) -> pd.DataFrame:
    # bucket is one of a fixed set chosen in the UI ("minute", "hour"), never user text.
    assert bucket in {"minute", "hour"}
    return _df(conn, f"""
        SELECT date_trunc('{bucket}', created_at) AS t, version, count(*) AS requests
        FROM predictions WHERE model_name = %s AND created_at >= %s
        GROUP BY 1, 2 ORDER BY 1""", (model, since))


def latency(conn, model: str, since: datetime) -> pd.DataFrame:
    return _df(conn, """
        SELECT version, count(*) AS requests,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
               percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99_ms,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms - upstream_latency_ms)
                   AS router_overhead_p95_ms
        FROM predictions WHERE model_name = %s AND created_at >= %s
        GROUP BY version ORDER BY version""", (model, since))


def latency_over_time(conn, model: str, since: datetime, bucket: str) -> pd.DataFrame:
    assert bucket in {"minute", "hour"}
    return _df(conn, f"""
        SELECT date_trunc('{bucket}', created_at) AS t, version,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms
        FROM predictions WHERE model_name = %s AND created_at >= %s
        GROUP BY 1, 2 ORDER BY 1""", (model, since))


def label_coverage(conn, model: str, since: datetime) -> pd.DataFrame:
    return _df(conn, """
        SELECT p.version, count(*) AS predictions, count(f.request_id) AS labeled
        FROM predictions p LEFT JOIN feedback f USING (request_id)
        WHERE p.model_name = %s AND p.created_at >= %s GROUP BY p.version ORDER BY p.version""",
               (model, since))


def latest_ab(conn, model: str) -> pd.DataFrame:
    return _df(conn, """
        SELECT * FROM ab_results
        WHERE model_name = %s AND run_id = (
            SELECT run_id FROM ab_results WHERE model_name = %s ORDER BY run_at DESC, id DESC LIMIT 1)
        ORDER BY version_a, version_b""", (model, model))


def ab_history(conn, model: str, since: datetime) -> pd.DataFrame:
    return _df(conn, """SELECT run_at, version_a, version_b, accuracy_a, accuracy_b, p_value, significant,
                               winner, action
                        FROM ab_results WHERE model_name = %s AND run_at >= %s ORDER BY run_at""",
               (model, since))


def latest_drift(conn, model: str) -> pd.DataFrame:
    return _df(conn, """
        SELECT version, feature, kind, test, statistic, p_value, psi, drifted, n_recent, run_at
        FROM drift_reports
        WHERE model_name = %s AND run_id = (
            SELECT run_id FROM drift_reports WHERE model_name = %s ORDER BY run_at DESC, id DESC LIMIT 1)
        ORDER BY drifted DESC, psi DESC""", (model, model))


def drift_over_time(conn, model: str, since: datetime) -> pd.DataFrame:
    return _df(conn, """
        SELECT run_at, version, feature, psi, drifted FROM drift_reports
        WHERE model_name = %s AND run_at >= %s ORDER BY run_at""", (model, since))
