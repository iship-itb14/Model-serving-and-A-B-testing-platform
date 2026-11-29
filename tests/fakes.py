"""In-process stand-ins used by component and e2e tests.

``FakeBus`` mimics the Pub/Sub semantics the consumer depends on:
* publish() returns an already-resolved future (or a failed one when ``fail_publish`` is set);
* each published message is delivered to the subscribed handler for its topic;
* a nacked message, or one never acked before ``redeliver_unacked()``, is delivered again
  (at-least-once), with ``delivery_attempt`` incremented.
"""

from __future__ import annotations

import itertools
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future


class FakeMessage:
    _ids = itertools.count(1)

    def __init__(self, bus: FakeBus, topic: str, data: bytes, attributes: dict[str, str]) -> None:
        self.bus = bus
        self.topic = topic
        self.data = data
        self.attributes = attributes
        self.message_id = str(next(self._ids))
        self.delivery_attempt: int | None = 1
        self.acked = False
        self.nacked = False

    def ack(self) -> None:
        self.acked = True
        self.bus._settled(self)

    def nack(self) -> None:
        self.nacked = True
        self.bus._settled(self, redeliver=True)


class FakeBus:
    def __init__(self) -> None:
        self.handlers: dict[str, Callable[[FakeMessage], None]] = {}
        self.published: dict[str, list[FakeMessage]] = defaultdict(list)
        self.inflight: dict[str, FakeMessage] = {}
        self.fail_publish = False
        self.lock = threading.Lock()
        self.closed = False

    # Publisher protocol
    def publish(self, topic: str, data: bytes, **attributes: str) -> Future[str]:
        fut: Future[str] = Future()
        if self.fail_publish:
            fut.set_exception(RuntimeError("publish failed (injected)"))
            return fut
        msg = FakeMessage(self, topic, data, dict(attributes))
        with self.lock:
            self.published[topic].append(msg)
        fut.set_result(msg.message_id)
        self._deliver(msg)
        return fut

    def close(self) -> None:
        self.closed = True

    # Subscriber side
    def subscribe(self, topic: str, handler: Callable[[FakeMessage], None]) -> None:
        self.handlers[topic] = handler

    def _deliver(self, msg: FakeMessage) -> None:
        handler = self.handlers.get(msg.topic)
        if handler is None:
            return
        msg.acked = msg.nacked = False
        with self.lock:
            self.inflight[msg.message_id] = msg
        handler(msg)

    def _settled(self, msg: FakeMessage, redeliver: bool = False) -> None:
        with self.lock:
            self.inflight.pop(msg.message_id, None)
        if redeliver:
            msg.delivery_attempt = (msg.delivery_attempt or 1) + 1

    def redeliver_unacked(self) -> int:
        """Simulate the ack deadline expiring (e.g. the consumer crashed): redeliver everything
        that was nacked or never settled."""
        with self.lock:
            pending = [m for msgs in self.published.values() for m in msgs if not m.acked]
        for m in pending:
            self._deliver(m)
        return len(pending)

    def messages(self, topic: str) -> list[FakeMessage]:
        return list(self.published[topic])
