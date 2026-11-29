"""Management API: upload, baselines, deploy, split, undeploy, reconcile (Layer 2).

Uses the real serving code in local subprocesses instead of Kubernetes pods.
"""

import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from helpers import upload, wait_status

from modelgate.common.keys import endpoint_key, split_key
from modelgate.management.app import create_app
from modelgate.management.deployer import LocalProcessDeployer

pytestmark = pytest.mark.component


@pytest.fixture
def mgmt(settings, redis_client):
    deployer = LocalProcessDeployer(settings, bind_host="127.0.0.1")
    app = create_app(settings, deployer=deployer)
    with TestClient(app) as client:
        yield client, deployer, app.state.registry
    deployer.shutdown()


def test_upload_creates_row_baselines_and_files(mgmt, artifacts, settings, pool):
    client, _, _ = mgmt
    row = upload(client, artifacts, None, "churn_v1.joblib")
    assert row["version"] == "v1" and row["status"] == "registered"
    assert "Churn" not in row["feature_names"] and len(row["feature_names"]) == 19
    with pool.connection() as c:
        b = {r["feature"]: r for r in c.execute("SELECT * FROM training_baselines").fetchall()}
    assert b["MonthlyCharges"]["kind"] == "numeric"
    assert b["Contract"]["kind"] == "categorical" and b["SeniorCitizen"]["kind"] == "categorical"
    assert sum(b["Contract"]["baseline"]["counts"].values()) == b["Contract"]["n"] == 4930
    assert sum(b["tenure"]["baseline"]["proportions"]) == pytest.approx(1.0)
    store = settings.storage_root.removeprefix("file://")
    meta = json.loads(Path(f"{store}/models/churn/v1/metadata.json").read_text())
    assert meta["format"] == "sklearn" and meta["model_file"] == "model.joblib"
    assert set(meta["example"]) == set(row["feature_names"])
    # Auto-versioning continues from the highest vN.
    assert upload(client, artifacts, None, "churn_v2.joblib")["version"] == "v2"


@pytest.mark.parametrize("data,files_override,code", [
    ({"name": "Bad_Name", "format": "sklearn"}, None, 422),
    ({"name": "churn", "format": "pmml"}, None, 422),
    ({"name": "churn", "format": "sklearn", "label_column": "nope"}, None, 422),
    ({"name": "churn", "format": "sklearn", "feature_names": "tenure,ghost"}, None, 422),
    ({"name": "churn", "format": "sklearn"}, {"training_sample": ("s.csv", b"")}, 422),
])
def test_upload_validation(mgmt, artifacts, data, files_override, code):
    client, _, _ = mgmt
    files = {"model_file": ("m.joblib", (artifacts / "churn_v1.joblib").read_bytes()),
             "training_sample": ("s.csv", (artifacts / "training_sample.csv").read_bytes())}
    files.update(files_override or {})
    assert client.post("/models", data=data, files=files).status_code == code


def test_duplicate_version_conflict(mgmt, artifacts):
    client, _, _ = mgmt
    upload(client, artifacts, "v1", "churn_v1.joblib")
    files = {"model_file": ("m", b"x"), "training_sample": ("s.csv", (artifacts / "training_sample.csv").read_bytes())}
    resp = client.post("/models", data={"name": "churn", "version": "v1", "format": "sklearn",
                                        "label_column": "Churn"}, files=files)
    assert resp.status_code == 409


def test_deploy_split_undeploy_lifecycle(mgmt, artifacts, redis_client):
    client, deployer, _ = mgmt
    upload(client, artifacts, "v1", "churn_v1.joblib")
    upload(client, artifacts, "v2", "churn_v2.joblib")
    upload(client, artifacts, "v3", "churn_v1.onnx", fmt="onnx", classes="0,1")

    # Splitting traffic to a version that is not live is refused.
    assert client.put("/models/churn/split", json={"weights": {"v1": 100}}).status_code == 409

    t0 = time.monotonic()
    assert client.post("/models/churn/versions/v1/deploy").status_code == 202
    assert client.post("/models/churn/versions/v1/deploy").status_code == 409  # already deploying
    v1 = wait_status(client, "churn", "v1", {"live", "failed"})
    assert v1["status"] == "live", v1
    assert v1["deploy_seconds"] < 60 and time.monotonic() - t0 < 60
    # First live version gets all traffic; its endpoint is in Redis and actually serves.
    assert redis_client.hgetall(split_key("churn")) == {"v1": "100"}
    ep = redis_client.get(endpoint_key("churn", "v1"))
    assert httpx.get(f"{ep}/metadata").json()["version"] == "v1"

    for v in ("v2", "v3"):
        client.post(f"/models/churn/versions/{v}/deploy")
    for v in ("v2", "v3"):
        assert wait_status(client, "churn", v, {"live", "failed"})["status"] == "live"
    # New versions join at 0% and do not disturb the running split.
    assert redis_client.hgetall(split_key("churn")) == {"v1": "100", "v2": "0", "v3": "0"}

    r = client.put("/models/churn/split", json={"weights": {"v1": 90, "v2": 10}})
    assert r.status_code == 200 and r.json()["weights"] == {"v1": 90, "v2": 10, "v3": 0}
    assert redis_client.hgetall(split_key("churn")) == {"v1": "90", "v2": "10", "v3": "0"}
    assert client.put("/models/churn/split", json={"weights": {"v1": 90, "v2": 5}}).status_code == 422
    assert client.put("/models/churn/split", json={"weights": {"v9": 100}}).status_code == 422
    assert client.get("/models/churn/split").json()["weights"] == {"v1": 90, "v2": 10, "v3": 0}

    # Undeploying a version that still has traffic is refused; at 0% it is allowed.
    assert client.delete("/models/churn/versions/v2/deploy").status_code == 409
    resp = client.delete("/models/churn/versions/v3/deploy")
    assert resp.status_code == 200 and resp.json()["status"] == "stopped"
    assert redis_client.hgetall(split_key("churn")) == {"v1": "90", "v2": "10"}
    assert redis_client.get(endpoint_key("churn", "v3")) is None
    assert deployer.endpoint("churn", "v3") is None

    history = client.get("/models/churn").json()
    assert {v["version"]: v["status"] for v in history["versions"]} == {"v1": "live", "v2": "live", "v3": "stopped"}


def test_broken_model_marks_deploy_failed(mgmt, artifacts):
    client, deployer, _ = mgmt
    files = {"model_file": ("junk.joblib", b"this is not a pickle"),
             "training_sample": ("s.csv", (artifacts / "training_sample.csv").read_bytes())}
    assert client.post("/models", data={"name": "churn", "version": "v9", "format": "sklearn",
                                        "label_column": "Churn"}, files=files).status_code == 201
    client.post("/models/churn/versions/v9/deploy")
    row = wait_status(client, "churn", "v9", {"live", "failed"})
    assert row["status"] == "failed" and "exited" in row["status_detail"]
    assert deployer.endpoint("churn", "v9") is None


def test_model_whose_self_test_fails_is_not_deployed(mgmt, artifacts):
    """A loadable model that cannot predict on the training example must fail the deploy."""
    client, _, _ = mgmt
    # v2 expects 19 features; claim the features are only the 3 numeric columns.
    upload(client, artifacts, "v1", "churn_v2.joblib", feature_names="tenure,MonthlyCharges,TotalCharges")
    client.post("/models/churn/versions/v1/deploy")
    assert wait_status(client, "churn", "v1", {"live", "failed"})["status"] == "failed"


def test_reconcile_restores_redis_after_flush_and_heals_dead_version(mgmt, artifacts, redis_client):
    client, deployer, registry = mgmt
    upload(client, artifacts, "v1", "churn_v1.joblib")
    client.post("/models/churn/versions/v1/deploy")
    wait_status(client, "churn", "v1", {"live"})

    redis_client.flushdb()  # Memorystore Basic restart: all keys gone
    registry.reconcile()
    assert redis_client.hgetall(split_key("churn")) == {"v1": "100"}
    assert redis_client.get(endpoint_key("churn", "v1")) is not None

    old = redis_client.get(endpoint_key("churn", "v1"))
    deployer.kill("churn", "v1")  # pod crash
    registry.reconcile()
    row = wait_status(client, "churn", "v1", {"live"})
    new = redis_client.get(endpoint_key("churn", "v1"))
    assert row["status"] == "live" and new != old
    assert httpx.get(f"{new}/health/ready").status_code == 200
