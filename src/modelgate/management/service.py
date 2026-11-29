"""Model registry, deployment orchestration, and traffic-split management.

Source of truth vs. cache
-------------------------
PostgreSQL is the source of truth: model versions (``models``) and traffic splits (``split_changes``,
latest row per model). Redis holds only what the router needs on every request (``split:*``,
``endpoint:*``). Memorystore Basic tier has no replica and, without RDB snapshots (off by default),
loses its data on restart or maintenance, which would otherwise silently break routing;
``reconcile()`` (run at startup and every ``RECONCILE_INTERVAL_S``) rewrites
Redis from PostgreSQL and the live cluster state, and resumes deploys interrupted by a restart.

Concurrency
-----------
Every change to one model's split (user PUT, a deploy finishing, an undeploy) runs inside a
transaction holding ``pg_advisory_xact_lock(hashtext(model))``, so concurrent writers serialize and
no update is lost. Redis is written while the lock is held and before commit; if Redis fails the
transaction rolls back, and if the commit fails after Redis was written, the next reconcile repairs it.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import redis
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from modelgate.common.binning import categorical_baseline, infer_kind, numeric_baseline
from modelgate.common.config import Settings
from modelgate.common.keys import endpoint_key, split_key
from modelgate.common.storage import join_uri, store_for
from modelgate.management.deployer import Deployer, DeployError, DeploySpec
from modelgate.serving.loader import MODEL_FILENAMES

log = logging.getLogger(__name__)

RECONCILE_INTERVAL_S = 30.0
FORMATS = tuple(MODEL_FILENAMES)


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class Invalid(Exception):
    pass


def _jsonable(v: Any) -> Any:
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _row_out(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for k in ("created_at", "updated_at", "deploy_requested_at", "live_at"):
        if out.get(k) is not None:
            out[k] = out[k].isoformat()
    if out.get("deploy_requested_at") and out.get("live_at"):
        out["deploy_seconds"] = round(
            (row["live_at"] - row["deploy_requested_at"]).total_seconds(), 2)
    return out


class Registry:
    def __init__(self, settings: Settings, pool: ConnectionPool, r: redis.Redis, deployer: Deployer) -> None:
        self.s = settings
        self.pool = pool
        self.redis = r
        self.deployer = deployer
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="deploy")
        self._inflight: set[tuple[str, str]] = set()
        self._inflight_lock = threading.Lock()
        self._stop = threading.Event()

    # ------------------------------------------------------------------------------------------
    # Upload (Flow A steps 1-3)
    # ------------------------------------------------------------------------------------------
    def _next_version(self, cur, name: str) -> str:
        cur.execute("SELECT version FROM models WHERE name = %s", (name,))
        nums = [int(m.group(1)) for r in cur.fetchall() if (m := re.fullmatch(r"v(\d+)", r["version"]))]
        return f"v{max(nums, default=0) + 1}"

    def register(
        self,
        name: str,
        version: str | None,
        fmt: str,
        model_bytes: bytes,
        sample_csv: bytes,
        label_column: str | None = None,
        feature_names: list[str] | None = None,
        classes: list[str] | None = None,
        categorical_features: list[str] | None = None,
    ) -> dict[str, Any]:
        if fmt not in FORMATS:
            raise Invalid(f"format must be one of {FORMATS}")
        if not model_bytes:
            raise Invalid("model file is empty")
        try:
            sample = pd.read_csv(io.BytesIO(sample_csv))
        except Exception as exc:
            raise Invalid(f"training sample is not a readable CSV: {exc}") from exc
        if sample.empty:
            raise Invalid("training sample has no rows")
        if label_column is not None and label_column not in sample.columns:
            raise Invalid(f"label_column {label_column!r} not in training sample")
        if feature_names is None:
            feature_names = [c for c in sample.columns if c != label_column]
        missing = [f for f in feature_names if f not in sample.columns]
        if missing:
            raise Invalid(f"feature_names not in training sample: {missing}")
        if not feature_names:
            raise Invalid("no features")
        if len(set(feature_names)) != len(feature_names):
            raise Invalid("duplicate feature names")
        cat_override = set(categorical_features or [])
        unknown_cat = cat_override - set(feature_names)
        if unknown_cat:
            raise Invalid(f"categorical_features not in features: {sorted(unknown_cat)}")

        baselines: list[tuple[str, str, int, dict]] = []
        for f in feature_names:
            values = [_jsonable(v) for v in sample[f].tolist()]
            kind = "categorical" if f in cat_override else infer_kind(values)
            try:
                if kind == "numeric":
                    b = numeric_baseline(values, self.s.baseline_numeric_bins, self.s.baseline_max_sample)
                    n = int(np.isfinite(pd.to_numeric(sample[f], errors="coerce")).sum())
                else:
                    b = categorical_baseline(values)
                    n = len(values)
            except ValueError as exc:
                raise Invalid(f"feature {f!r}: {exc}") from exc
            baselines.append((f, kind, n, b))

        example = {f: _jsonable(sample.iloc[0][f]) for f in feature_names}
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
            version = version or self._next_version(cur, name)
            cur.execute("SELECT 1 FROM models WHERE name = %s AND version = %s", (name, version))
            if cur.fetchone():
                raise Conflict(f"{name}:{version} already exists")
            uri = join_uri(self.s.storage_root, "models", name, version)
            meta = {
                "name": name,
                "version": version,
                "format": fmt,
                "model_file": MODEL_FILENAMES[fmt],
                "feature_names": feature_names,
                "classes": classes,
                "feature_kinds": {f: k for f, k, _, _ in baselines},
                "example": example,
                "uploaded_at": datetime.now(UTC).isoformat(),
            }
            cur.execute(
                """INSERT INTO models (name, version, format, storage_uri, status, feature_names, label_column)
                   VALUES (%s, %s, %s, %s, 'registered', %s, %s) RETURNING *""",
                (name, version, fmt, uri, Jsonb(feature_names), label_column),
            )
            row = cur.fetchone()
            cur.executemany(
                """INSERT INTO training_baselines (model_name, version, feature, kind, n, baseline)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                [(name, version, f, k, n, Jsonb(b)) for f, k, n, b in baselines],
            )
            # Storage writes happen inside the transaction: if they fail, the rows roll back.
            # Model file first, metadata last, so a reader that sees metadata sees a complete model.
            store = store_for(uri)
            store.put_bytes(join_uri(uri, MODEL_FILENAMES[fmt]), model_bytes)
            store.put_bytes(join_uri(uri, "metadata.json"), json.dumps(meta).encode(), "application/json")
        log.info("model registered", extra={"model": name, "version": version, "format": fmt,
                                            "features": len(feature_names)})
        return _row_out(row)

    # ------------------------------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------------------------------
    def get_version(self, name: str, version: str) -> dict[str, Any]:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT * FROM models WHERE name = %s AND version = %s",
                               (name, version)).fetchone()
        if row is None:
            raise NotFound(f"{name}:{version} not found")
        return _row_out(row)

    def list_models(self) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT * FROM models ORDER BY name, id").fetchall()
        models: dict[str, dict[str, Any]] = {}
        for r in rows:
            models.setdefault(r["name"], {"name": r["name"], "versions": []})["versions"].append(_row_out(r))
        for name, m in models.items():
            m["split"] = self.get_split(name)
        return list(models.values())

    def get_model(self, name: str) -> dict[str, Any]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT * FROM models WHERE name = %s ORDER BY id", (name,)).fetchall()
        if not rows:
            raise NotFound(f"model {name!r} not found")
        return {"name": name, "versions": [_row_out(r) for r in rows], "split": self.get_split(name)}

    def get_split(self, name: str, conn=None) -> dict[str, int]:
        sql = "SELECT weights FROM split_changes WHERE model_name = %s ORDER BY id DESC LIMIT 1"
        if conn is not None:
            row = conn.execute(sql, (name,)).fetchone()
        else:
            with self.pool.connection() as c:
                row = c.execute(sql, (name,)).fetchone()
        return {k: int(v) for k, v in row["weights"].items()} if row else {}

    # ------------------------------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------------------------------
    def _write_split(self, cur, name: str, weights: dict[str, int], source: str) -> None:
        """Caller holds the model's advisory lock inside an open transaction."""
        cur.execute("INSERT INTO split_changes (model_name, weights, source) VALUES (%s, %s, %s)",
                    (name, Jsonb(weights), source))
        pipe = self.redis.pipeline(transaction=True)
        pipe.delete(split_key(name))
        if weights:
            pipe.hset(split_key(name), mapping={v: str(w) for v, w in weights.items()})
        pipe.execute()
        log.info("split updated", extra={"model": name, "weights": weights, "source": source})

    def set_split(self, name: str, weights: dict[str, int], source: str = "api") -> dict[str, int]:
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
            cur.execute("SELECT version, status FROM models WHERE name = %s", (name,))
            status = {r["version"]: r["status"] for r in cur.fetchall()}
            if not status:
                raise NotFound(f"model {name!r} not found")
            unknown = [v for v in weights if v not in status]
            if unknown:
                raise Invalid(f"unknown versions: {unknown}")
            not_live = [v for v, w in weights.items() if w > 0 and status[v] != "live"]
            if not_live:
                raise Conflict(f"versions are not live and cannot receive traffic: {not_live}")
            # Every live version stays in the split (unlisted ones get 0) so the router's view of
            # the model is complete; non-live versions listed with weight 0 are dropped.
            final = {v: 0 for v, st in status.items() if st == "live"}
            final.update({v: w for v, w in weights.items() if status[v] == "live"})
            if sum(final.values()) != 100:
                raise Invalid("weights of live versions must sum to 100")
            self._write_split(cur, name, final, source)
        return final

    # ------------------------------------------------------------------------------------------
    # Deploy (Flow A steps 4-6)
    # ------------------------------------------------------------------------------------------
    def request_deploy(self, name: str, version: str) -> dict[str, Any]:
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute("SELECT * FROM models WHERE name = %s AND version = %s FOR UPDATE",
                               (name, version)).fetchone()
            if row is None:
                raise NotFound(f"{name}:{version} not found")
            if row["status"] in ("deploying", "live"):
                raise Conflict(f"{name}:{version} is already {row['status']}")
            row = conn.execute(
                """UPDATE models SET status = 'deploying', status_detail = NULL, deploy_requested_at = now(),
                          live_at = NULL, updated_at = now()
                   WHERE name = %s AND version = %s RETURNING *""", (name, version)).fetchone()
        self._submit_deploy(name, version, row["storage_uri"])
        return _row_out(row)

    def _submit_deploy(self, name: str, version: str, uri: str) -> None:
        with self._inflight_lock:
            if (name, version) in self._inflight:
                return
            self._inflight.add((name, version))
        self._executor.submit(self._deploy_worker, name, version, uri)

    def _deploy_worker(self, name: str, version: str, uri: str) -> None:
        spec = DeploySpec(name, version, uri)
        try:
            self.deployer.deploy(spec)
            url = self.deployer.wait_ready(spec, self.s.deploy_timeout_s)
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
                cur.execute("SELECT status FROM models WHERE name = %s AND version = %s FOR UPDATE",
                            (name, version))
                row = cur.fetchone()
                if row is None or row["status"] != "deploying":
                    log.warning("deploy finished but version no longer deploying; cleaning up",
                                extra={"model": name, "version": version})
                    self.deployer.delete(name, version)
                    return
                # Endpoint goes into Redis before the version can get any weight.
                self.redis.set(endpoint_key(name, version), url)
                current = self.get_split(name, conn=conn)
                if sum(current.values()) == 0:
                    new = {**{v: 0 for v in current}, version: 100}  # first live version takes all traffic
                else:
                    new = {**current, version: current.get(version, 0)}  # new versions start at 0%
                if new != current:
                    self._write_split(cur, name, new, "deploy")
                cur.execute(
                    """UPDATE models SET status = 'live', endpoint = %s, live_at = now(), updated_at = now()
                       WHERE name = %s AND version = %s""", (url, name, version))
            log.info("version live", extra={"model": name, "version": version, "endpoint": url})
        except Exception as exc:  # noqa: BLE001 - any failure marks the version failed
            detail = str(exc) if isinstance(exc, DeployError) else f"{exc.__class__.__name__}: {exc}"
            log.error("deploy failed", extra={"model": name, "version": version, "detail": detail})
            try:
                self.deployer.delete(name, version)
            except Exception:
                log.exception("cleanup after failed deploy also failed")
            with self.pool.connection() as conn:
                conn.execute(
                    """UPDATE models SET status = 'failed', status_detail = %s, updated_at = now()
                       WHERE name = %s AND version = %s AND status = 'deploying'""",
                    (detail[:2000], name, version))
        finally:
            with self._inflight_lock:
                self._inflight.discard((name, version))

    def undeploy(self, name: str, version: str) -> dict[str, Any]:
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
            cur.execute("SELECT status FROM models WHERE name = %s AND version = %s FOR UPDATE", (name, version))
            row = cur.fetchone()
            if row is None:
                raise NotFound(f"{name}:{version} not found")
            if row["status"] not in ("live", "failed"):
                raise Conflict(f"{name}:{version} is {row['status']}, not live")
            current = self.get_split(name, conn=conn)
            if current.get(version, 0) > 0:
                raise Conflict(f"{name}:{version} still receives {current[version]}% of traffic; "
                               "move its traffic to another version first")
            if version in current:
                new = {v: w for v, w in current.items() if v != version}
                self._write_split(cur, name, new, "undeploy")
            self.redis.delete(endpoint_key(name, version))
            cur.execute("""UPDATE models SET status = 'stopped', endpoint = NULL, updated_at = now()
                           WHERE name = %s AND version = %s RETURNING *""", (name, version))
            out = cur.fetchone()
        self.deployer.delete(name, version)
        return _row_out(out)

    # ------------------------------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------------------------------
    def reconcile(self) -> None:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT name, version, status, storage_uri, endpoint FROM models "
                "WHERE status IN ('live', 'deploying')").fetchall()
            names = {r["name"] for r in conn.execute("SELECT DISTINCT model_name AS name FROM split_changes")}
        for r in rows:
            name, version = r["name"], r["version"]
            if r["status"] == "deploying":
                self._submit_deploy(name, version, r["storage_uri"])  # no-op if already in flight
                continue
            try:
                url = self.deployer.endpoint(name, version)
            except Exception:
                log.exception("reconcile: endpoint lookup failed", extra={"model": name, "version": version})
                continue
            if url is None:
                log.warning("reconcile: live version has no running endpoint; redeploying",
                            extra={"model": name, "version": version})
                with self.pool.connection() as conn:
                    conn.execute("""UPDATE models SET status = 'deploying', deploy_requested_at = now(),
                                    live_at = NULL, updated_at = now() WHERE name = %s AND version = %s""",
                                 (name, version))
                self._submit_deploy(name, version, r["storage_uri"])
                continue
            if self.redis.get(endpoint_key(name, version)) != url:
                self.redis.set(endpoint_key(name, version), url)
                log.info("reconcile: restored endpoint", extra={"model": name, "version": version})
            if r["endpoint"] != url:
                with self.pool.connection() as conn:
                    conn.execute("UPDATE models SET endpoint = %s WHERE name = %s AND version = %s",
                                 (url, name, version))
        for name in names:
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
                want = self.get_split(name, conn=conn)
                have = {k: int(v) for k, v in self.redis.hgetall(split_key(name)).items()}
                if have != want:
                    pipe = self.redis.pipeline(transaction=True)
                    pipe.delete(split_key(name))
                    if want:
                        pipe.hset(split_key(name), mapping={v: str(w) for v, w in want.items()})
                    pipe.execute()
                    log.info("reconcile: restored split", extra={"model": name, "weights": want})

    def run_reconcile_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.reconcile()
            except Exception:
                log.exception("reconcile failed")
            self._stop.wait(RECONCILE_INTERVAL_S)

    def close(self) -> None:
        self._stop.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
