"""Router against real Redis and real serving processes, with a fake publisher (Layer 2)."""

import uuid
from collections import Counter

import pytest
from fakes import FakeBus
from fastapi.testclient import TestClient
from helpers import upload, wait_status

from modelgate.common.keys import endpoint_key, split_key
from modelgate.common.schemas import decode_message
from modelgate.management.app import create_app as create_mgmt
from modelgate.management.deployer import LocalProcessDeployer
from modelgate.router.app import create_app as create_router

pytestmark = pytest.mark.component

ROW = {"tenure": 2, "MonthlyCharges": 85.0, "TotalCharges": 170.0, "gender": "Female", "SeniorCitizen": "No",
       "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
       "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
       "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
       "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}


@pytest.fixture
def stack(settings, redis_client, artifacts):
    deployer = LocalProcessDeployer(settings, bind_host="127.0.0.1")
    with TestClient(create_mgmt(settings, deployer=deployer)) as mgmt:
        upload(mgmt, artifacts, "v1", "churn_v1.joblib")
        upload(mgmt, artifacts, "v2", "churn_v2.joblib")
        # Sequential on purpose: the first version to go live takes 100% of traffic, so deploying
        # both at once would make "which version is v100%" a race.
        for v in ("v1", "v2"):
            mgmt.post(f"/models/churn/versions/{v}/deploy")
            assert wait_status(mgmt, "churn", v, {"live", "failed"})["status"] == "live"
        bus = FakeBus()
        with TestClient(create_router(settings, publisher=bus)) as router:
            yield mgmt, router, bus, deployer
    deployer.shutdown()


def test_predict_returns_prediction_and_logs_after_response(stack):
    _, router, bus, _ = stack
    r = router.post("/predict/churn", json={"features": ROW})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["version"] == "v1" and body["prediction"] in {"0", "1"}
    assert r.headers["x-request-id"] == body["request_id"]
    assert "router;dur=" in r.headers["server-timing"]
    msgs = bus.messages("prediction-logs")
    assert len(msgs) == 1
    log = decode_message(msgs[0].data)
    assert str(log.request_id) == body["request_id"]
    assert log.version == "v1" and log.features == ROW and log.prediction == body["prediction"]
    assert log.upstream_latency_ms <= log.latency_ms


def test_split_change_applies_to_next_request(stack):
    mgmt, router, _, _ = stack
    assert router.post("/predict/churn", json={"features": ROW}).json()["version"] == "v1"
    assert mgmt.put("/models/churn/split", json={"weights": {"v1": 0, "v2": 100}}).status_code == 200
    assert router.post("/predict/churn", json={"features": ROW}).json()["version"] == "v2"


def test_traffic_split_within_2pct_over_1000_requests(stack):
    mgmt, router, _, _ = stack
    mgmt.put("/models/churn/split", json={"weights": {"v1": 90, "v2": 10}})
    counts = Counter(router.post("/predict/churn", json={"features": ROW}).json()["version"] for _ in range(1000))
    assert counts["v1"] + counts["v2"] == 1000
    assert abs(counts["v2"] / 1000 - 0.10) <= 0.02, counts


def test_error_paths(stack):
    _, router, bus, deployer = stack
    assert router.post("/predict/nosuchmodel", json={"features": ROW}).status_code == 404
    assert router.post("/predict/BAD!", json={"features": ROW}).status_code == 404
    assert router.post("/predict/churn", json={"features": {}}).status_code == 422
    assert router.post("/predict/churn", content=b"not json",
                       headers={"content-type": "application/json"}).status_code == 422
    missing = dict(ROW)
    del missing["tenure"]
    r = router.post("/predict/churn", json={"features": missing})
    assert r.status_code == 422 and "tenure" in str(r.json()["detail"])
    deployer.kill("churn", "v1")  # pod down, router still has its address
    r = router.post("/predict/churn", json={"features": ROW})
    assert r.status_code == 503 and r.json()["request_id"]
    assert bus.messages("prediction-logs") == []  # failed requests are not logged as predictions


def test_missing_endpoint_and_zero_weights(stack, redis_client):
    _, router, _, _ = stack
    redis_client.delete(endpoint_key("churn", "v1"))
    assert router.post("/predict/churn", json={"features": ROW}).status_code == 503
    redis_client.hset(split_key("churn"), mapping={"v1": "0", "v2": "0"})
    assert router.post("/predict/churn", json={"features": ROW}).status_code == 503


def test_sticky_entity_assignment(stack):
    mgmt, router, _, _ = stack
    mgmt.put("/models/churn/split", json={"weights": {"v1": 50, "v2": 50}})
    for user in ("alice", "bob", "carol"):
        seen = {router.post("/predict/churn", json={"features": ROW},
                            headers={"x-entity-id": user}).json()["version"] for _ in range(10)}
        assert len(seen) == 1


def test_feedback_published_and_publish_failure_is_reported(stack):
    _, router, bus, _ = stack
    rid = str(uuid.uuid4())
    r = router.post("/feedback", json={"request_id": rid, "label": 1})
    assert r.status_code == 202
    fb = decode_message(bus.messages("feedback-logs")[0].data)
    assert str(fb.request_id) == rid and fb.label == "1"
    assert router.post("/feedback", json={"request_id": "nope", "label": 1}).status_code == 422
    bus.fail_publish = True
    assert router.post("/feedback", json={"request_id": rid, "label": 1}).status_code == 503


def test_prediction_publish_failure_does_not_fail_request(stack):
    _, router, bus, _ = stack
    bus.fail_publish = True
    assert router.post("/predict/churn", json={"features": ROW}).status_code == 200
    assert router.get("/metrics").json()["publish_failures"] == 1


def test_upstream_transport_error_retried_once(stack):
    """A stale pooled connection (ReadError) is retried on a fresh one; a persistent failure is 503."""
    import httpx

    _, router, _, _ = stack
    app = router.app
    real = app.state.http
    calls = {"n": 0}

    async def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadError("connection closed by peer", request=request)
        resp = await real.post(str(request.url), content=request.content, headers=dict(request.headers))
        return httpx.Response(resp.status_code, content=resp.content, headers=resp.headers)

    app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(flaky))
    try:
        r = router.post("/predict/churn", json={"features": ROW})
        assert r.status_code == 200 and calls["n"] == 2

        async def always_fail(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(always_fail))
        assert router.post("/predict/churn", json={"features": ROW}).status_code == 503
    finally:
        app.state.http = real
