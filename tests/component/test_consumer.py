"""Log consumer against real PostgreSQL with a fake Pub/Sub (Layer 2)."""

import json
import time
import uuid
from datetime import UTC, datetime

import pytest
from fakes import FakeBus

from modelgate.common.schemas import FeedbackLog, PredictionLog, encode_message
from modelgate.consumer.processor import LogProcessor

pytestmark = pytest.mark.component
TOPIC, FB, DLQ = "prediction-logs", "feedback-logs", "dead-letter"


def pred_msg(rid=None, version="v1", prediction="1"):
    return PredictionLog(request_id=rid or uuid.uuid4(), model="churn", version=version,
                         features={"tenure": 5, "Contract": "One year"}, prediction=prediction,
                         probabilities={"0": 0.2, "1": 0.8}, latency_ms=5.0, upstream_latency_ms=4.0,
                         timestamp=datetime.now(UTC))


def wait_for(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def setup(pool):
    bus = FakeBus()
    proc = LogProcessor(pool, bus, DLQ, batch_size=50, max_wait_s=0.05)
    bus.subscribe(TOPIC, proc.handle)
    bus.subscribe(FB, proc.handle)
    proc.start()
    yield bus, proc, pool
    proc.stop()


def count(pool, table):
    with pool.connection() as c:
        return c.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]


def test_valid_messages_inserted_and_acked_after_commit(setup):
    bus, _, pool = setup
    msgs = [pred_msg() for _ in range(120)]
    for m in msgs:
        bus.publish(TOPIC, encode_message(m))
    assert wait_for(lambda: count(pool, "predictions") == 120)
    assert wait_for(lambda: all(m.acked for m in bus.messages(TOPIC)))
    with pool.connection() as c:
        row = c.execute("SELECT * FROM predictions WHERE request_id = %s", (msgs[0].request_id,)).fetchone()
    assert row["features"] == {"tenure": 5, "Contract": "One year"}
    assert row["probabilities"] == {"0": 0.2, "1": 0.8}
    assert row["schema_version"] == 1


def test_redelivered_duplicates_are_absorbed(setup):
    bus, proc, pool = setup
    m = pred_msg()
    for _ in range(3):  # Pub/Sub at-least-once: same message delivered three times
        bus.publish(TOPIC, encode_message(m))
    assert wait_for(lambda: all(x.acked for x in bus.messages(TOPIC)))
    assert count(pool, "predictions") == 1
    assert proc.stats.duplicates == 2


def test_invalid_message_goes_to_dead_letter_and_is_acked(setup):
    bus, _, pool = setup
    good = pred_msg()
    bad = json.loads(encode_message(pred_msg()))
    bad["schema_version"] = 99
    bus.publish(TOPIC, json.dumps(bad).encode(), model="churn")
    bus.publish(TOPIC, b"{garbage")
    bus.publish(TOPIC, encode_message(good))
    assert wait_for(lambda: len(bus.messages(DLQ)) == 2)
    assert wait_for(lambda: all(x.acked for x in bus.messages(TOPIC)))
    dl = bus.messages(DLQ)
    assert "error" in dl[0].attributes and dl[0].attributes["model"] == "churn"
    assert count(pool, "predictions") == 1


def test_db_failure_nacks_then_redelivery_succeeds(pool):
    """Simulates the consumer losing its database mid-test: nothing is acked, nothing is lost."""

    class BrokenPool:
        def connection(self):
            raise RuntimeError("database unavailable")

    bus = FakeBus()
    broken = LogProcessor(BrokenPool(), bus, DLQ, batch_size=50, max_wait_s=0.05)
    bus.subscribe(TOPIC, broken.handle)
    broken.start()
    msgs = [pred_msg() for _ in range(30)]
    for m in msgs:
        bus.publish(TOPIC, encode_message(m))
    assert wait_for(lambda: broken.stats.nacked == 30)
    broken.stop()
    assert not any(m.acked for m in bus.messages(TOPIC))

    # A healthy replacement consumer receives the redeliveries.
    healthy = LogProcessor(pool, bus, DLQ, batch_size=50, max_wait_s=0.05)
    bus.subscribe(TOPIC, healthy.handle)
    healthy.start()
    assert bus.redeliver_unacked() == 30
    assert wait_for(lambda: count(pool, "predictions") == 30)
    healthy.stop()
    assert all(m.acked for m in bus.messages(TOPIC))


def test_consumer_killed_before_commit_loses_nothing(pool):
    """Messages taken off the queue but never committed are redelivered and inserted exactly once."""
    bus = FakeBus()
    dead = LogProcessor(pool, bus, DLQ)
    bus.subscribe(TOPIC, dead.handle)  # writer thread never started: messages pile up un-acked
    msgs = [pred_msg() for _ in range(40)]
    for m in msgs:
        bus.publish(TOPIC, encode_message(m))
    assert count(pool, "predictions") == 0

    fresh = LogProcessor(pool, bus, DLQ, batch_size=25, max_wait_s=0.05)
    bus.subscribe(TOPIC, fresh.handle)
    fresh.start()
    bus.redeliver_unacked()
    assert wait_for(lambda: count(pool, "predictions") == 40)
    fresh.stop()


def test_feedback_upsert_and_early_arrival(setup):
    bus, proc, pool = setup
    rid = uuid.uuid4()
    # Label arrives before its prediction: must still be stored (no FK by design).
    bus.publish(FB, encode_message(FeedbackLog(request_id=rid, label="0", timestamp=datetime.now(UTC))))
    bus.publish(TOPIC, encode_message(pred_msg(rid=rid, prediction="1")))
    assert wait_for(lambda: count(pool, "feedback") == 1 and count(pool, "predictions") == 1)
    # A corrected label replaces the old one.
    bus.publish(FB, encode_message(FeedbackLog(request_id=rid, label="1", timestamp=datetime.now(UTC))))
    assert wait_for(lambda: proc.stats.inserted_feedback == 2)
    with pool.connection() as c:
        assert c.execute("SELECT label FROM feedback WHERE request_id = %s", (rid,)).fetchone()["label"] == "1"
