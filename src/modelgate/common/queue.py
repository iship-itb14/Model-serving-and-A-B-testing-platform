"""Messaging over Google Cloud Pub/Sub.

The rest of the code depends only on the small ``Publisher`` / ``InboundMessage`` interfaces here,
which keeps the consumer's ack/nack logic unit-testable without the cloud. Setting the standard
``PUBSUB_EMULATOR_HOST`` environment variable points the same client code at the local emulator.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Protocol

log = logging.getLogger(__name__)


class Publisher(Protocol):
    def publish(self, topic: str, data: bytes, **attributes: str) -> Future[str]: ...
    def close(self) -> None: ...


class InboundMessage(Protocol):
    data: bytes
    attributes: dict[str, str]
    message_id: str
    delivery_attempt: int | None

    def ack(self) -> None: ...
    def nack(self) -> None: ...


class PubSubPublisher:
    """Batched, non-blocking publisher.

    ``publish`` returns immediately with a future; the client library batches messages on a background
    thread and retries transient errors. Batching for at most 20 ms keeps log delivery prompt while
    amortizing RPCs under load.
    """

    def __init__(self, project: str, max_latency_s: float = 0.02, max_messages: int = 500) -> None:
        from google.cloud import pubsub_v1

        self._project = project
        self._client = pubsub_v1.PublisherClient(
            batch_settings=pubsub_v1.types.BatchSettings(
                max_messages=max_messages, max_bytes=1_000_000, max_latency=max_latency_s
            )
        )
        self._paths: dict[str, str] = {}
        self._lock = threading.Lock()

    def _path(self, topic: str) -> str:
        with self._lock:
            if topic not in self._paths:
                self._paths[topic] = self._client.topic_path(self._project, topic)
            return self._paths[topic]

    def publish(self, topic: str, data: bytes, **attributes: str) -> Future[str]:
        future = self._client.publish(self._path(topic), data, **attributes)

        def _done(f: Future[str]) -> None:
            exc = f.exception()
            if exc is not None:
                log.error("publish failed", extra={"topic": topic, "error": repr(exc)})

        future.add_done_callback(_done)
        return future

    def close(self) -> None:
        # Flushes pending batches before returning, so a graceful shutdown loses nothing.
        self._client.stop()


class PubSubSubscriber:
    """Streaming-pull subscriber with flow control (bounded in-flight messages)."""

    def __init__(self, project: str, max_messages: int = 1000) -> None:
        from google.cloud import pubsub_v1

        self._project = project
        self._client = pubsub_v1.SubscriberClient()
        self._flow = pubsub_v1.types.FlowControl(max_messages=max_messages)
        self._futures: list = []

    def subscribe(self, subscription: str, callback: Callable[[InboundMessage], None]) -> None:
        path = self._client.subscription_path(self._project, subscription)
        fut = self._client.subscribe(path, callback=callback, flow_control=self._flow)
        self._futures.append(fut)
        log.info("subscribed", extra={"subscription": path})

    def wait(self) -> None:
        """Block until a subscription stream fails (then re-raise) or ``close`` is called."""
        for fut in self._futures:
            fut.result()

    def close(self) -> None:
        for fut in self._futures:
            fut.cancel()
        for fut in self._futures:
            # Cancellation surfaces as an exception from result(); that is the expected outcome here.
            with contextlib.suppress(Exception):
                fut.result(timeout=30)
        self._client.close()
