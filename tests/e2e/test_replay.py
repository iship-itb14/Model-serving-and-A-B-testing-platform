"""Layer 3: end-to-end replay tests (proposal Section 6).

The whole platform runs locally: management API, router (real HTTP server), serving versions (real
uvicorn subprocesses), log consumer writing to real PostgreSQL, and the drift / A/B jobs. Only
Pub/Sub is replaced by an in-process fake with the same at-least-once semantics.

Checks, mapped to the proposal's success table:
* log completeness: every served request is in `predictions`, every label in `feedback` (100%)
* traffic split accuracy within 2 percentage points of configured weights
* the A/B job's verdict matches the model that is better offline
* injected drift (MonthlyCharges +30%, ramped) is flagged within 3 drift-job runs, and unshifted
  traffic is not flagged
"""

from __future__ import annotations

import asyncio
import json
import math
import socket
import threading
import time
from datetime import UTC, datetime

import pytest
import uvicorn
from fakes import FakeBus
from fastapi.testclient import TestClient
from helpers import upload, wait_status

from modelgate.analytics.ab_job import run_ab
from modelgate.analytics.abtest import required_sample_size
from modelgate.analytics.drift_job import run_drift
from modelgate.consumer.processor import LogProcessor
from modelgate.management.app import create_app as create_mgmt
from modelgate.management.deployer import LocalProcessDeployer
from modelgate.router.app import create_app as create_router
from modelgate.tools.replay import load_rows, plan, replay
from modelgate.tools.verify import check_split

pytestmark = pytest.mark.e2e


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Platform:
    def __init__(self, settings, mgmt, deployer, router_url, bus, processor, pool):
        self.settings, self.mgmt, self.deployer = settings, mgmt, deployer
        self.router_url, self.bus, self.processor, self.pool = router_url, bus, processor, pool

    def count(self, sql: str, params=()) -> int:
        with self.pool.connection() as c:
            return c.execute(sql, params).fetchone()["n"]

    def wait_logged(self, request_ids: list[str], timeout: float = 60) -> tuple[int, int]:
        deadline = time.monotonic() + timeout
        while True:
            n_p = self.count("SELECT count(*) AS n FROM predictions WHERE request_id = ANY(%s::uuid[])",
                             (request_ids,))
            n_f = self.count("SELECT count(*) AS n FROM feedback WHERE request_id = ANY(%s::uuid[])",
                             (request_ids,))
            if (n_p == n_f == len(request_ids)) or time.monotonic() > deadline:
                return n_p, n_f
            time.sleep(0.2)


@pytest.fixture
def platform(settings, redis_client, pool, artifacts):
    deployer = LocalProcessDeployer(settings, bind_host="127.0.0.1")
    bus = FakeBus()
    processor = LogProcessor(pool, bus, settings.dead_letter_topic, batch_size=500, max_wait_s=0.1)
    bus.subscribe(settings.prediction_topic, processor.handle)
    bus.subscribe(settings.feedback_topic, processor.handle)
    processor.start()

    port = _port()
    server = uvicorn.Server(uvicorn.Config(create_router(settings, publisher=bus), host="127.0.0.1",
                                           port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        assert time.monotonic() < deadline, "router did not start"
        time.sleep(0.05)

    with TestClient(create_mgmt(settings, deployer=deployer)) as mgmt:
        for v, f in (("v1", "churn_v1.joblib"), ("v2", "churn_v2.joblib")):
            upload(mgmt, artifacts, v, f)
            mgmt.post(f"/models/churn/versions/{v}/deploy")
            row = wait_status(mgmt, "churn", v, {"live", "failed"})
            assert row["status"] == "live", row
            assert row["deploy_seconds"] < 60
        yield Platform(settings, mgmt, deployer, f"http://127.0.0.1:{port}", bus, processor, pool)

    server.should_exit = True
    thread.join(10)
    processor.stop()
    deployer.shutdown()


def _replay(p: Platform, artifacts, sample=None, seed=7, **kw):
    rows, labels = load_rows(artifacts / "replay_set.csv", "Churn", ["customerID"])
    order = plan(len(rows), sample, seed)
    return asyncio.run(replay(p.router_url, "churn", rows, labels, order, rate=0, concurrency=32, **kw))


def test_ab_replay_log_completeness_split_and_verdict(platform, artifacts, settings):
    p = platform
    assert p.mgmt.put("/models/churn/split", json={"weights": {"v1": 50, "v2": 50}}).status_code == 200

    # Size the experiment first. Offline, v1 and v2 differ by ~3.2 accuracy points on the replay
    # population; detecting that with 99.9% power at alpha=0.05 needs ~8.3k labeled requests per arm.
    offline = json.loads((artifacts / "offline_report.json").read_text())
    per_arm = required_sample_size(offline["v1"]["replay_accuracy"], offline["v2"]["replay_accuracy"],
                                   alpha=0.05, power=0.999)
    total = 2 * per_arm + 200
    # Bootstrap traffic: independent draws (with replacement) from the 2,113-row labeled replay set.
    recs = _replay(p, artifacts, sample=total, seed=11)
    ok = [r for r in recs if r.status == 200]
    failed = [(r.status, r.error) for r in recs if r.status != 200]
    assert not failed, f"{len(failed)} requests failed: {failed[:5]}"
    assert all(r.feedback_status == 202 for r in ok)

    # 1) Log completeness: 100% of predictions and labels reach PostgreSQL, with no duplicates.
    n_pred, n_fb = p.wait_logged([r.request_id for r in ok])
    assert (n_pred, n_fb) == (total, total)
    assert p.count("SELECT count(*) AS n FROM predictions") == total

    # 2) Split accuracy.
    split = check_split([r.version for r in ok], {"v1": 50, "v2": 50}, 2.0)
    assert split["pass"], split

    # 3) A/B verdict vs offline truth.
    results = run_ab(p.pool, settings)
    assert len(results) == 1
    res = results[0]
    offline_best = max(offline, key=lambda v: offline[v]["replay_accuracy"])
    assert res["winner"] == offline_best, res
    assert res["p_value"] < 0.05
    # Online accuracy per version should sit close to its offline accuracy on the same population.
    for v, acc in (("v1", res["accuracy_a"]), ("v2", res["accuracy_b"])):
        assert abs(acc - offline[v]["replay_accuracy"]) < 0.02, (v, acc, offline[v])


def test_split_90_10_over_full_replay_set(platform, artifacts):
    p = platform
    p.mgmt.put("/models/churn/split", json={"weights": {"v1": 90, "v2": 10}})
    recs = _replay(p, artifacts, feedback=False)
    ok = [r for r in recs if r.status == 200]
    assert len(ok) == len(recs) == 2113
    res = check_split([r.version for r in ok], {"v1": 90, "v2": 10}, 2.0)
    assert res["pass"], res


def test_router_overhead_p95_under_15ms(platform, artifacts):
    """Proposal metric: latency the router adds (< 15 ms p95), measured below saturation.

    Here the router runs as a thread inside the pytest process and shares the GIL with the replay
    client and the log consumer. Under the saturating load of the other tests, its Server-Timing
    "own time" also counts waiting for the GIL, which is test-harness contention, not router cost
    (in production the router has its own pod). So this measures with 2 concurrent clients.
    """
    p = platform
    p.mgmt.put("/models/churn/split", json={"weights": {"v1": 90, "v2": 10}})
    rows, labels = load_rows(artifacts / "replay_set.csv", "Churn", ["customerID"])
    recs = asyncio.run(replay(p.router_url, "churn", rows, labels, plan(len(rows), 600, 5),
                              rate=0, concurrency=2, feedback=False))
    ok = [r for r in recs if r.status == 200]
    assert len(ok) == 600
    overhead = sorted(r.router_overhead_ms for r in ok[100:])  # first 100 requests are warm-up
    p95 = overhead[math.ceil(0.95 * len(overhead)) - 1]
    assert p95 < 15, p95


def _seed_labeled(p: Platform, version: str, n: int, correct: int) -> None:
    """Insert n labeled predictions for one version directly (deterministic A/B outcome)."""
    import uuid

    from psycopg.types.json import Jsonb

    now = datetime.now(UTC)
    with p.pool.connection() as c, c.cursor() as cur:
        rows = [(uuid.uuid4(), i < correct) for i in range(n)]
        cur.executemany(
            """INSERT INTO predictions (request_id, model_name, version, features, prediction, latency_ms,
                                        upstream_latency_ms, created_at, schema_version)
               VALUES (%s, 'churn', %s, %s, '1', 1, 1, %s, 1)""",
            [(rid, version, Jsonb({"x": 1}), now) for rid, _ in rows])
        cur.executemany("INSERT INTO feedback (request_id, label, created_at) VALUES (%s, %s, %s)",
                        [(rid, "1" if ok else "0", now) for rid, ok in rows])


def test_auto_rollback_moves_traffic_off_worse_version(platform, settings):
    """Mechanism test: the A/B job, on a clear loss for v2 at the strict rollback alpha, calls the
    management API and moves all of v2's traffic to v1. Outcomes are seeded so the test is exact."""
    p = platform
    p.mgmt.put("/models/churn/split", json={"weights": {"v1": 70, "v2": 30}})
    _seed_labeled(p, "v1", 2000, 1700)  # 85%
    _seed_labeled(p, "v2", 2000, 1500)  # 75%  -> z ~ 7.9

    # The A/B job reaches the management API over HTTP; serve the TestClient's app on a real port.
    port = _port()
    server = uvicorn.Server(uvicorn.Config(p.mgmt.app, host="127.0.0.1", port=port, log_level="warning",
                                           lifespan="off"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    while not server.started:
        time.sleep(0.05)
    try:
        s = settings.model_copy(update={"auto_rollback": True, "management_url": f"http://127.0.0.1:{port}"})
        res = run_ab(p.pool, s)[0]
        assert res["action"] == "rollback: moved 30% from v2 to v1", res
        assert p.mgmt.get("/models/churn/split").json()["weights"] == {"v1": 100, "v2": 0}
        # Idempotent: the next run sees v2 at 0% and takes no further action.
        assert run_ab(p.pool, s)[0]["action"] is None
    finally:
        server.should_exit = True
        t.join(10)
    with p.pool.connection() as c:
        src = c.execute("SELECT source FROM split_changes ORDER BY id DESC LIMIT 1").fetchone()["source"]
    assert src == "auto-rollback"


def test_no_rollback_without_significance(platform, settings):
    p = platform
    p.mgmt.put("/models/churn/split", json={"weights": {"v1": 50, "v2": 50}})
    _seed_labeled(p, "v1", 300, 243)  # 81%
    _seed_labeled(p, "v2", 300, 237)  # 79%
    s = settings.model_copy(update={"auto_rollback": True, "management_url": "http://127.0.0.1:9"})
    res = run_ab(p.pool, s)[0]
    assert res["winner"] is None and res["action"] is None
    assert p.mgmt.get("/models/churn/split").json()["weights"] == {"v1": 50, "v2": 50}


def test_drift_detected_within_three_runs_and_no_false_alarm(platform, artifacts, settings):
    p = platform
    rows, labels = load_rows(artifacts / "replay_set.csv", "Churn", ["customerID"])

    def drift_run(n: int, seed: int, **drift) -> dict:
        """Send one chunk of traffic, wait until it is logged, then run the drift job once with a
        window covering exactly that chunk (one CronJob interval)."""
        start = datetime.now(UTC)
        recs = asyncio.run(replay(p.router_url, "churn", rows, labels, plan(len(rows), n, seed),
                                  concurrency=32, feedback=False, **drift))
        ids = [r.request_id for r in recs if r.status == 200]
        assert len(ids) == n
        deadline = time.monotonic() + 30
        while p.count("SELECT count(*) AS n FROM predictions WHERE request_id = ANY(%s::uuid[])", (ids,)) < n:
            assert time.monotonic() < deadline, "logs did not land"
            time.sleep(0.1)
        return run_drift(p.pool, settings, now=datetime.now(UTC), window_start=start)

    # Unshifted traffic: no alert for any feature (false-alarm check), over several runs.
    for seed in (101, 102, 103):
        clean = drift_run(400, seed)
        assert len(clean["checked"]) == 2 and not clean["alerts"], clean

    # Gradual drift: MonthlyCharges ramps from x1.0 to x1.3 over 1,000 requests; successive runs see
    # 400 requests each, continuing the same ramp.
    detected_at = None
    for run in range(1, 4):
        summary = drift_run(400, 200 + run, drift_feature="MonthlyCharges", drift_factor=1.3,
                            drift_ramp=1000, drift_offset=(run - 1) * 400)
        flagged = {f for a in summary["alerts"] for f in a["features"]}
        assert flagged <= {"MonthlyCharges"}, f"unrelated features flagged: {flagged}"
        if "MonthlyCharges" in flagged:
            detected_at = run
            break
    assert detected_at is not None, "drift not detected within 3 runs"
    with p.pool.connection() as c:
        rows_ = c.execute("""SELECT version, psi, p_value FROM drift_reports
                             WHERE feature = 'MonthlyCharges' AND drifted ORDER BY id""").fetchall()
    assert {r["version"] for r in rows_} == {"v1", "v2"}
