"""Log consumer process: subscribes to prediction and feedback logs and writes them to PostgreSQL.

Run: ``python -m modelgate.consumer.main``
"""

from __future__ import annotations

import logging
import signal
import threading

from modelgate.common.config import get_settings
from modelgate.common.db import make_pool, migrate
from modelgate.common.logging import configure_logging
from modelgate.common.queue import PubSubPublisher, PubSubSubscriber
from modelgate.consumer.processor import LogProcessor

log = logging.getLogger("modelgate.consumer")


def main() -> None:
    s = get_settings()
    configure_logging("consumer", s.log_level)
    migrate(s.database_url)
    pool = make_pool(s.database_url, s.db_pool_min, s.db_pool_max)
    dlq = PubSubPublisher(s.gcp_project)
    processor = LogProcessor(pool, dlq, s.dead_letter_topic)
    processor.start()

    subscriber = PubSubSubscriber(s.gcp_project)
    subscriber.subscribe(s.prediction_subscription, processor.handle)
    subscriber.subscribe(s.feedback_subscription, processor.handle)

    stopping = threading.Event()

    def _shutdown(signum, _frame) -> None:
        if stopping.is_set():
            return
        stopping.set()
        log.info("shutting down", extra={"signal": signum})
        # Stop pulling first, then drain what we already hold (each is acked only after commit;
        # anything not committed in time is simply redelivered to another consumer).
        threading.Thread(target=subscriber.close, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        subscriber.wait()
    except Exception:
        if not stopping.is_set():
            log.exception("subscription stream failed")
            raise
    finally:
        processor.stop()
        dlq.close()
        pool.close()
        log.info("consumer stopped", extra={"stats": processor.stats.__dict__})


if __name__ == "__main__":
    main()
