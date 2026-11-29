"""Management API (internal; reached by data scientists via port-forward and by the dashboard).

* ``POST   /models``                                   upload model + training sample (multipart)
* ``GET    /models`` / ``GET /models/{name}``          list versions, statuses, current split
* ``GET    /models/{name}/versions/{v}``               one version
* ``POST   /models/{name}/versions/{v}/deploy``        start a deploy (202; poll the version status)
* ``DELETE /models/{name}/versions/{v}/deploy``        stop a version (must have 0% traffic)
* ``GET    /models/{name}/split`` / ``PUT ...``        read / change traffic weights live
"""

from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Any

import redis
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from modelgate.common.config import Settings, get_settings
from modelgate.common.db import make_pool, migrate
from modelgate.common.logging import configure_logging
from modelgate.common.schemas import NAME_RE, VERSION_RE, SplitRequest
from modelgate.management.deployer import Deployer, make_deployer
from modelgate.management.service import Conflict, Invalid, NotFound, Registry

log = logging.getLogger("modelgate.management")

MAX_UPLOAD_BYTES = 512 * 1024 * 1024


def _parse_list(raw: str | None, field: str) -> list[str] | None:
    """Accept a JSON array or a comma-separated string."""
    if raw is None or not raw.strip():
        return None
    raw = raw.strip()
    if raw.startswith("["):
        try:
            val = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(422, f"{field}: invalid JSON") from exc
        if not isinstance(val, list) or not all(isinstance(x, str | int) for x in val):
            raise HTTPException(422, f"{field}: must be a list of strings")
        return [str(x) for x in val]
    return [x.strip() for x in raw.split(",") if x.strip()]


def _check_ids(name: str, version: str | None = None) -> None:
    if not NAME_RE.match(name):
        raise HTTPException(422, "invalid model name (1-32 chars of [a-z0-9-])")
    if version is not None and not VERSION_RE.match(version):
        raise HTTPException(422, "invalid version (1-16 chars of [a-z0-9-])")


async def _read_limited(f: UploadFile, what: str) -> bytes:
    data = await f.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{what} larger than {MAX_UPLOAD_BYTES} bytes")
    return data


def create_app(settings: Settings | None = None, deployer: Deployer | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging("management", settings.log_level)
        migrate(settings.database_url)
        pool = make_pool(settings.database_url, settings.db_pool_min, settings.db_pool_max)
        r = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        registry = Registry(settings, pool, r, deployer or make_deployer(settings))
        app.state.registry = registry
        loop = threading.Thread(target=registry.run_reconcile_loop, daemon=True, name="reconcile")
        loop.start()
        yield
        registry.close()
        pool.close()
        r.close()

    app = FastAPI(title="ModelGate management API", lifespan=lifespan)

    @app.exception_handler(NotFound)
    async def _nf(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(Conflict)
    async def _cf(_: Request, exc: Conflict) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(Invalid)
    async def _iv(_: Request, exc: Invalid) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    def reg(request: Request) -> Registry:
        return request.app.state.registry

    @app.post("/models", status_code=201)
    async def upload(
        request: Request,
        name: Annotated[str, Form()],
        format: Annotated[str, Form()],
        model_file: Annotated[UploadFile, File()],
        training_sample: Annotated[UploadFile, File()],
        version: Annotated[str | None, Form()] = None,
        label_column: Annotated[str | None, Form()] = None,
        feature_names: Annotated[str | None, Form()] = None,
        classes: Annotated[str | None, Form()] = None,
        categorical_features: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        _check_ids(name, version or None)
        model_bytes = await _read_limited(model_file, "model_file")
        sample_bytes = await _read_limited(training_sample, "training_sample")
        return await run_in_threadpool(
            reg(request).register,
            name, version or None, format, model_bytes, sample_bytes,
            label_column or None,
            _parse_list(feature_names, "feature_names"),
            _parse_list(classes, "classes"),
            _parse_list(categorical_features, "categorical_features"),
        )

    @app.get("/models")
    def list_models(request: Request) -> list[dict[str, Any]]:
        return reg(request).list_models()

    @app.get("/models/{name}")
    def get_model(name: str, request: Request) -> dict[str, Any]:
        _check_ids(name)
        return reg(request).get_model(name)

    @app.get("/models/{name}/versions/{version}")
    def get_version(name: str, version: str, request: Request) -> dict[str, Any]:
        _check_ids(name, version)
        return reg(request).get_version(name, version)

    @app.post("/models/{name}/versions/{version}/deploy", status_code=202)
    def deploy(name: str, version: str, request: Request) -> dict[str, Any]:
        _check_ids(name, version)
        return reg(request).request_deploy(name, version)

    @app.delete("/models/{name}/versions/{version}/deploy")
    def undeploy(name: str, version: str, request: Request) -> dict[str, Any]:
        _check_ids(name, version)
        return reg(request).undeploy(name, version)

    @app.get("/models/{name}/split")
    def get_split(name: str, request: Request) -> dict[str, Any]:
        _check_ids(name)
        reg(request).get_model(name)  # 404 for unknown models
        return {"model": name, "weights": reg(request).get_split(name)}

    @app.put("/models/{name}/split")
    def put_split(name: str, body: SplitRequest, request: Request) -> dict[str, Any]:
        _check_ids(name)
        source = request.headers.get("x-split-source", "api")[:32]
        return {"model": name, "weights": reg(request).set_split(name, body.weights, source=source)}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready(request: Request) -> JSONResponse:
        try:
            r = reg(request)
            r.redis.ping()
            with r.pool.connection() as conn:
                conn.execute("SELECT 1")
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"status": "unavailable", "error": str(exc)}, status_code=503)
        return JSONResponse({"status": "ready"})

    return app


def app_factory() -> FastAPI:  # uvicorn --factory modelgate.management.app:app_factory
    return create_app()
