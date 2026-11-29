"""Router: the single stable prediction URL.

Hot path for ``POST /predict/{model}`` (proposal Flow B):
1. in ONE Redis round trip (Lua script), read ``split:{model}``, bump the model's request counter,
   and fetch every version's endpoint; pick a version (block-randomized weighted choice, see
   ``selection.py``);
2. forward the request to that version's serving pod;
3. return the prediction with a ``request_id``;
4. *after* the response is sent, publish the log message to Pub/Sub (never blocks the client).

Nothing is cached locally, so a split change made through the management API applies to the very
next request.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask

from modelgate.common.config import Settings, get_settings
from modelgate.common.keys import ROUTE_LUA, endpoint_key, seq_key, split_key
from modelgate.common.logging import configure_logging, request_id_var
from modelgate.common.queue import Publisher, PubSubPublisher
from modelgate.common.schemas import (
    NAME_RE,
    FeedbackLog,
    FeedbackRequest,
    PredictionLog,
    PredictRequest,
    PredictResponse,
    ServingResponse,
    encode_message,
)
from modelgate.router.selection import NoRoutableVersion, choose_version

log = logging.getLogger("modelgate.router")

# Serving pods run uvicorn with --timeout-keep-alive SERVING_KEEPALIVE_S (see deployer / Dockerfile).
SERVING_KEEPALIVE_S = 30
UPSTREAM_KEEPALIVE_S = 15.0


class Counters:
    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.published = 0
        self.publish_failures = 0
        self.by_version: dict[str, int] = {}
        self.lock = threading.Lock()


def create_app(
    settings: Settings | None = None,
    publisher: Publisher | None = None,
    redis_client: aioredis.Redis | None = None,
) -> FastAPI:
    """App factory. Tests inject a fake publisher; production builds the Pub/Sub publisher."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging("router", settings.log_level)
        app.state.redis = redis_client or aioredis.from_url(
            settings.redis_url, decode_responses=True, max_connections=settings.upstream_max_connections
        )
        app.state.http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.upstream_timeout_s),
            limits=httpx.Limits(
                max_connections=settings.upstream_max_connections,
                max_keepalive_connections=settings.upstream_max_connections,
                # Must be shorter than the serving pods' keep-alive timeout (SERVING_KEEPALIVE_S) so the
                # router retires idle connections before the server closes them; otherwise a request
                # can be written onto a connection the server is closing (ReadError race).
                keepalive_expiry=UPSTREAM_KEEPALIVE_S,
            ),
        )
        app.state.route_script = app.state.redis.register_script(ROUTE_LUA)
        app.state.publisher = publisher or PubSubPublisher(settings.gcp_project)
        app.state.counters = Counters()
        yield
        await app.state.http.aclose()
        # Flush buffered log messages before exit so a rolling update loses nothing.
        await asyncio.to_thread(app.state.publisher.close)
        if redis_client is None:
            await app.state.redis.aclose()

    app = FastAPI(title="ModelGate router", lifespan=lifespan)

    def _publish_prediction(msg: PredictionLog) -> None:
        counters: Counters = app.state.counters
        try:
            fut = app.state.publisher.publish(settings.prediction_topic, encode_message(msg),
                                              model=msg.model, version=msg.version)
        except Exception:
            with counters.lock:
                counters.publish_failures += 1
            log.exception("publish enqueue failed", extra={"request_id": str(msg.request_id)})
            return

        def _done(f) -> None:  # runs on the Pub/Sub client's thread, hence the lock
            ok = f.exception() is None
            with counters.lock:
                if ok:
                    counters.published += 1
                else:
                    counters.publish_failures += 1

        fut.add_done_callback(_done)

    async def _forward(endpoint: str, raw: bytes, request_id: uuid.UUID, target: str) -> httpx.Response:
        """POST to the serving pod, retrying ONCE on transport errors.

        Predictions are pure functions of the input, so repeating one is safe. Transport errors here
        are typically a pooled connection closed by the server or a pod that just terminated; a fresh
        connection succeeds. Timeouts are not retried: the deadline is already spent.
        """
        for attempt in (1, 2):
            try:
                return await app.state.http.post(
                    f"{endpoint}/predict",
                    content=raw,
                    headers={"content-type": "application/json", "x-request-id": str(request_id)},
                )
            except httpx.TimeoutException as exc:
                raise HTTPException(504, f"{target} timed out") from exc
            except httpx.TransportError as exc:
                if attempt == 2:
                    raise HTTPException(503, f"{target} unreachable: {exc.__class__.__name__}") from exc
                log.info("retrying upstream after transport error",
                         extra={"target": target, "error": exc.__class__.__name__})
        raise AssertionError("unreachable")

    @app.post("/predict/{model}", response_model=PredictResponse)
    async def predict(model: str, request: Request) -> JSONResponse:
        t0 = time.perf_counter()
        request_id = uuid.uuid4()
        token = request_id_var.set(str(request_id))
        counters: Counters = app.state.counters
        counters.requests += 1
        try:
            if not NAME_RE.match(model):
                raise HTTPException(404, f"unknown model {model!r}")
            raw = await request.body()
            try:
                body = PredictRequest.model_validate_json(raw)
            except ValidationError as exc:
                # include_input=False: raw input may be bytes (not JSON-serializable) and may hold
                # client data we should not echo into logs.
                raise HTTPException(422, exc.errors(include_url=False, include_context=False,
                                                    include_input=False)) from exc

            entity = request.headers.get("x-entity-id")
            use_seq = entity is None and settings.routing_strategy == "block"
            # One Redis round trip: split + sequence number + all endpoints (see keys.ROUTE_LUA).
            res = await app.state.route_script(
                keys=[split_key(model), seq_key(model)],
                args=[endpoint_key(model, ""), "1" if use_seq else "0"])
            if not res:
                raise HTTPException(404, f"model {model!r} has no live versions")
            flat, seq, eps = res
            split = dict(zip(flat[0::2], flat[1::2], strict=True))
            endpoints = dict(zip(flat[0::2], eps, strict=True))
            try:
                version = choose_version(split, entity_id=entity, model=model,
                                         sequence=int(seq) if use_seq else None, salt=settings.routing_salt)
            except NoRoutableVersion as exc:
                raise HTTPException(503, str(exc)) from exc
            endpoint = endpoints.get(version)
            if not endpoint:
                raise HTTPException(503, f"no endpoint registered for {model}:{version}")

            t_up = time.perf_counter()
            resp = await _forward(endpoint, raw, request_id, f"{model}:{version}")
            upstream_ms = (time.perf_counter() - t_up) * 1000
            if resp.status_code == 422:
                raise HTTPException(422, resp.json().get("detail", "invalid features"))
            if resp.status_code != 200:
                raise HTTPException(502, f"{model}:{version} returned HTTP {resp.status_code}")
            served = ServingResponse.model_validate_json(resp.content)

            total_ms = (time.perf_counter() - t0) * 1000
            counters.by_version[f"{model}:{version}"] = counters.by_version.get(f"{model}:{version}", 0) + 1
            msg = PredictionLog(
                request_id=request_id,
                model=model,
                version=version,
                features=body.features,
                prediction=served.prediction,
                probabilities=served.probabilities,
                latency_ms=round(total_ms, 3),
                upstream_latency_ms=round(upstream_ms, 3),
                timestamp=datetime.now(UTC),
            )
            out = PredictResponse(
                request_id=request_id,
                model=model,
                version=version,
                prediction=served.prediction,
                probabilities=served.probabilities,
                latency_ms=round(total_ms, 3),
            )
            overhead = total_ms - upstream_ms
            return JSONResponse(
                out.model_dump(mode="json"),
                headers={
                    "x-request-id": str(request_id),
                    "x-model-version": version,
                    "server-timing": f"router;dur={overhead:.3f}, upstream;dur={upstream_ms:.3f}",
                },
                background=BackgroundTask(_publish_prediction, msg),
            )
        except HTTPException as exc:
            counters.errors += 1
            log.warning("predict failed", extra={"model": model, "status": exc.status_code,
                                                 "detail": str(exc.detail)})
            return JSONResponse({"detail": exc.detail, "request_id": str(request_id)},
                                status_code=exc.status_code, headers={"x-request-id": str(request_id)})
        finally:
            request_id_var.reset(token)

    @app.post("/feedback", status_code=202)
    async def feedback(body: FeedbackRequest) -> dict[str, Any]:
        msg = FeedbackLog(request_id=body.request_id, label=body.label, timestamp=datetime.now(UTC))
        # Unlike prediction logs, the client is told whether the label was accepted, so wait for
        # Pub/Sub to acknowledge the publish (feedback is not on the latency-sensitive path).
        try:
            fut = app.state.publisher.publish(settings.feedback_topic, encode_message(msg))
            await asyncio.wait_for(asyncio.wrap_future(fut), timeout=10)
        except Exception as exc:
            log.exception("feedback publish failed", extra={"request_id": str(body.request_id)})
            raise HTTPException(503, "could not record feedback, retry") from exc
        return {"request_id": str(body.request_id), "status": "accepted"}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready() -> JSONResponse:
        try:
            await app.state.redis.ping()
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"status": "redis unavailable", "error": str(exc)}, status_code=503)
        return JSONResponse({"status": "ready"})

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        c: Counters = app.state.counters
        return {"requests": c.requests, "errors": c.errors, "published": c.published,
                "publish_failures": c.publish_failures, "by_version": c.by_version}

    return app


def app_factory() -> FastAPI:  # uvicorn --factory modelgate.router.app:app_factory
    return create_app()
