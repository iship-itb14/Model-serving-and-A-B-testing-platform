"""Generic model-serving container.

One image serves every model: at startup it downloads ``metadata.json`` and the model file from
``MODELGATE_MODEL_URI`` (a gs:// or file:// directory), loads it, and only then reports ready.

Endpoints:
* ``GET  /health``        liveness: the process is up
* ``GET  /health/ready``  readiness: the model is loaded (Kubernetes routes traffic only after this)
* ``GET  /metadata``      model name, version, format, features
* ``POST /predict``       ``{"features": {...}}`` -> prediction + class probabilities
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic_settings import BaseSettings, SettingsConfigDict

from modelgate.common.logging import configure_logging, request_id_var
from modelgate.common.schemas import PredictRequest, ServingResponse
from modelgate.common.storage import join_uri, store_for
from modelgate.serving.loader import FeatureError, LoadedModel, ModelMetadata, load_model

log = logging.getLogger("modelgate.serving")


class ServingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MODELGATE_", extra="ignore")
    model_uri: str  # directory containing metadata.json and the model file
    log_level: str = "INFO"
    # Concurrent predictions allowed; default = CPUs available to this container (>= 1).
    inference_concurrency: int = 0


class State:
    model: LoadedModel | None = None
    inference_slots = threading.BoundedSemaphore(1)


state = State()


def available_cpus() -> int:
    """CPUs this container may use: the cgroup CPU quota if set (a 500m pod -> 1), else CPU affinity.

    os.cpu_count() / sched_getaffinity report the node's cores, not the pod's limit, inside Kubernetes.
    """
    try:  # cgroup v2
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def download_model_dir(model_uri: str, dest: Path) -> Path:
    store = store_for(model_uri)
    meta_bytes = store.get_bytes(join_uri(model_uri, "metadata.json"))
    meta = ModelMetadata.from_json(meta_bytes)
    (dest / "metadata.json").write_bytes(meta_bytes)
    (dest / meta.model_file).write_bytes(store.get_bytes(join_uri(model_uri, meta.model_file)))
    return dest


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = ServingSettings()
    configure_logging("serving", settings.log_level)
    state.inference_slots = threading.BoundedSemaphore(settings.inference_concurrency or available_cpus())
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="model-") as tmp:
        model_dir = download_model_dir(settings.model_uri, Path(tmp))
        model = load_model(model_dir)
    m = model.meta
    # Self-test on a training row before reporting ready: a model that loads but cannot predict
    # (wrong feature names, wrong dtypes) fails the deploy instead of failing live traffic.
    example = m.extra.get("example")
    if example:
        model.predict(example)
    state.model = model
    log.info(
        "model loaded",
        extra={"model": m.name, "version": m.version, "format": m.format,
               "load_ms": round((time.perf_counter() - t0) * 1000, 1)},
    )
    yield
    state.model = None


app = FastAPI(title="ModelGate serving", lifespan=lifespan)


# Probes are async so they run on the event loop and never queue behind inference threads; with
# sync handlers a burst of predictions could starve the liveness probe and get the pod restarted.
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
async def ready(response: Response) -> dict[str, str]:
    if state.model is None:
        response.status_code = 503
        return {"status": "loading"}
    return {"status": "ready"}


@app.get("/metadata")
async def metadata() -> dict:
    if state.model is None:
        raise HTTPException(503, "model not loaded")
    m = state.model.meta
    return {"name": m.name, "version": m.version, "format": m.format,
            "feature_names": m.feature_names, "classes": m.classes}


@app.post("/predict", response_model=ServingResponse)
def predict(body: PredictRequest, request: Request) -> ServingResponse:
    # Sync handler: FastAPI runs it in its threadpool so CPU-bound inference never blocks the loop.
    token = request_id_var.set(request.headers.get("x-request-id"))
    try:
        if state.model is None:
            raise HTTPException(503, "model not loaded")
        # Bound concurrent inference to the CPUs we have. Model code holds the GIL for much of its
        # work, so letting dozens of threadpool threads run it at once only adds contention
        # (throughput fell from ~130 to ~76 req/s at 16 concurrent requests without this).
        with state.inference_slots:
            t0 = time.perf_counter()
            try:
                prediction, probs = state.model.predict(body.features)
            except FeatureError as exc:
                log.info("rejected request", extra={"error": str(exc)})
                raise HTTPException(422, str(exc)) from exc
            ms = (time.perf_counter() - t0) * 1000
        return ServingResponse(prediction=prediction, probabilities=probs, model_latency_ms=round(ms, 3))
    finally:
        request_id_var.reset(token)
