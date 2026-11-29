"""Log consumer core: validate -> insert -> ack (proposal Flow C step 1).

Delivery guarantees
-------------------
* A message is acked only after the transaction containing its row has committed. If the process
  dies before that, Pub/Sub redelivers it (at-least-once), so nothing is lost.
* Redelivery can produce duplicates; ``request_id`` is the primary key and inserts use
  ``ON CONFLICT DO NOTHING``, so a duplicate is absorbed and acked (effectively exactly-once rows).
* Messages that fail schema validation can never succeed, so instead of being retried forever they
  are published to the dead-letter topic (with the error as an attribute) and then acked. If even the
  dead-letter publish fails they are nacked, and the subscription's own dead-letter policy is the
  final backstop.
* A database error nacks the whole batch for redelivery.

Throughput: messages arrive on Pub/Sub's callback threads and are handed to a single writer thread,
which inserts them in batches (up to ``batch_size`` messages or ``max_wait_s``) in one transaction.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import ValidationError

from modelgate.common.queue import InboundMessage, Publisher
from modelgate.common.schemas import FeedbackLog, PredictionLog, decode_message

log = logging.getLogger(__name__)

INSERT_PREDICTION = """
INSERT INTO predictions (request_id, model_name, version, features, prediction, probabilities,
                         latency_ms, upstream_latency_ms, created_at, schema_version)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (request_id) DO NOTHING
"""

# Latest label wins if a client corrects it; a redelivered duplicate rewrites the same value.
INSERT_FEEDBACK = """
INSERT INTO feedback (request_id, label, created_at) VALUES (%s, %s, %s)
ON CONFLICT (request_id) DO UPDATE SET label = EXCLUDED.label, created_at = EXCLUDED.created_at
WHERE feedback.created_at <= EXCLUDED.created_at
"""


@dataclass
class Stats:
    inserted_predictions: int = 0
    inserted_feedback: int = 0
    duplicates: int = 0
    dead_lettered: int = 0
    nacked: int = 0
    batches: int = 0


class LogProcessor:
    def __init__(
        self,
        pool: ConnectionPool,
        dead_letter: Publisher,
        dead_letter_topic: str,
        batch_size: int = 500,
        max_wait_s: float = 0.2,
    ) -> None:
        self.pool = pool
        self.dlq = dead_letter
        self.dlq_topic = dead_letter_topic
        self.batch_size = batch_size
        self.max_wait_s = max_wait_s
        self.stats = Stats()
        self._q: queue.Queue[InboundMessage] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # Called on Pub/Sub callback threads.
    def handle(self, msg: InboundMessage) -> None:
        self._q.put(msg)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="writer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set() or not self._q.empty():
            batch = self._collect()
            if batch:
                self.process_batch(batch)

    def _collect(self) -> list[InboundMessage]:
        batch: list[InboundMessage] = []
        try:
            batch.append(self._q.get(timeout=0.5))
        except queue.Empty:
            return batch
        deadline = time.monotonic() + self.max_wait_s
        while len(batch) < self.batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(self._q.get(timeout=remaining))
            except queue.Empty:
                break
        return batch

    def _dead_letter(self, msg: InboundMessage, error: str) -> None:
        try:
            fut = self.dlq.publish(
                self.dlq_topic, msg.data,
                error=error[:1000], source_message_id=str(msg.message_id),
                **{k: str(v) for k, v in dict(msg.attributes or {}).items() if k not in ("error",)},
            )
            fut.result(timeout=30)
        except Exception:
            log.exception("dead-letter publish failed; nacking", extra={"message_id": msg.message_id})
            msg.nack()
            self.stats.nacked += 1
            return
        log.warning("message dead-lettered", extra={"message_id": msg.message_id, "error": error[:300]})
        msg.ack()
        self.stats.dead_lettered += 1

    def process_batch(self, batch: list[InboundMessage]) -> None:
        preds: list[tuple[InboundMessage, PredictionLog]] = []
        fbs: list[tuple[InboundMessage, FeedbackLog]] = []
        for msg in batch:
            try:
                parsed = decode_message(msg.data)
            except (ValidationError, ValueError) as exc:
                self._dead_letter(msg, str(exc))
                continue
            if isinstance(parsed, PredictionLog):
                preds.append((msg, parsed))
            else:
                fbs.append((msg, parsed))
        if not preds and not fbs:
            return
        try:
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                inserted = 0
                if preds:
                    cur.executemany(INSERT_PREDICTION, [
                        (p.request_id, p.model, p.version, Jsonb(p.features), p.prediction,
                         Jsonb(p.probabilities) if p.probabilities is not None else None,
                         p.latency_ms, p.upstream_latency_ms, p.timestamp, p.schema_version)
                        for _, p in preds
                    ])
                    # psycopg >= 3.1: rowcount after executemany is the total rows affected, so
                    # rows skipped by ON CONFLICT (redelivered duplicates) are not counted.
                    inserted = max(cur.rowcount, 0)
                if fbs:
                    cur.executemany(INSERT_FEEDBACK, [(f.request_id, f.label, f.timestamp) for _, f in fbs])
        except Exception:
            log.exception("batch insert failed; nacking", extra={"size": len(preds) + len(fbs)})
            for m, _ in (*preds, *fbs):
                m.nack()
            self.stats.nacked += len(preds) + len(fbs)
            return
        # Committed: now (and only now) acknowledge.
        for m, _ in (*preds, *fbs):
            m.ack()
        if preds:
            self.stats.inserted_predictions += inserted
            self.stats.duplicates += len(preds) - inserted
        self.stats.inserted_feedback += len(fbs)
        self.stats.batches += 1
        log.info("batch committed", extra={"predictions": len(preds), "feedback": len(fbs)})
