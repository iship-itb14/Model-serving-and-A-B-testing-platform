from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient


def upload(client: TestClient, artifacts: Path, version: str | None, model_file: str, fmt: str = "sklearn",
           name: str = "churn", **extra) -> dict:
    files = {
        "model_file": (model_file, (artifacts / model_file).read_bytes()),
        "training_sample": ("training_sample.csv", (artifacts / "training_sample.csv").read_bytes()),
    }
    data = {"name": name, "format": fmt, "label_column": "Churn", **extra}
    if version:
        data["version"] = version
    resp = client.post("/models", data=data, files=files)
    assert resp.status_code == 201, resp.text
    return resp.json()


def wait_status(client: TestClient, name: str, version: str, want: set[str], timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/models/{name}/versions/{version}").json()
        if body["status"] in want:
            return body
        time.sleep(0.2)
    raise AssertionError(f"{name}:{version} did not reach {want}; last={body}")
