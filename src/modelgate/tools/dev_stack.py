"""Run the platform as one local process, without Docker, Kubernetes or the Pub/Sub emulator.

    python -m modelgate.tools.dev_stack          # router :8000, management API :8001

Needs PostgreSQL and Redis (MODELGATE_DATABASE_URL / MODELGATE_REDIS_URL). Serving versions run as
local subprocesses; Pub/Sub is replaced by an in-memory bus feeding the real log consumer, so
prediction logs and feedback still land in PostgreSQL. The drift / A/B jobs and the dashboard are run
separately as usual (python -m modelgate.analytics.drift_job, streamlit run ...).

FOR DEVELOPMENT ONLY: the in-memory bus has no durability (a crash loses in-flight logs). Use Docker
Compose (real Pub/Sub emulator) or GKE for anything that measures delivery guarantees.
"""

from __future__ import annotations

import logging
import signal
import threading
from concurrent.futures import Future

import uvicorn

from modelgate.common.config import get_settings
from modelgate.common.db import make_pool, migrate
from modelgate.common.logging import configure_logging
from modelgate.consumer.processor import LogProcessor
from modelgate.management.app import create_app as create_mgmt
from modelgate.management.deployer import LocalProcessDeployer
from modelgate.router.app import create_app as create_router

log = logging.getLogger("modelgate.dev_stack")


class _Msg:
    def __init__(self, data: bytes, attributes: dict[str, str], mid: int) -> None:
        self.data, self.attributes, self.message_id, self.delivery_attempt = data, attributes, str(mid), 1

    def ack(self) -> None:
        pass

    def nack(self) -> None:
        log.error("message nacked in dev stack (no redelivery in memory mode)", extra={"id": self.message_id})


class InMemoryBus:
    def __init__(self) -> None:
        self.handlers: dict[str, object] = {}
        self.dead_letters: list[_Msg] = []
        self._n = 0
        self._lock = threading.Lock()

    def publish(self, topic: str, data: bytes, **attributes: str) -> Future[str]:
        with self._lock:
            self._n += 1
            msg = _Msg(data, attributes, self._n)
        handler = self.handlers.get(topic)
        if handler is not None:
            handler(msg)
        else:
            self.dead_letters.append(msg)
        fut: Future[str] = Future()
        fut.set_result(msg.message_id)
        return fut

    def close(self) -> None:
        pass


def main() -> None:
    s = get_settings().model_copy(update={"deployer": "local"})
    configure_logging("dev-stack", s.log_level)
    migrate(s.database_url)
    pool = make_pool(s.database_url, 1, 4)
    bus = InMemoryBus()
    processor = LogProcessor(pool, bus, s.dead_letter_topic)
    bus.handlers[s.prediction_topic] = processor.handle
    bus.handlers[s.feedback_topic] = processor.handle
    processor.start()

    deployer = LocalProcessDeployer(s, bind_host="127.0.0.1")
    servers = [
        uvicorn.Server(uvicorn.Config(create_mgmt(s, deployer=deployer), host="127.0.0.1", port=8001,
                                      log_level="warning")),
        uvicorn.Server(uvicorn.Config(create_router(s, publisher=bus), host="127.0.0.1", port=8000,
                                      log_level="warning", timeout_keep_alive=30)),
    ]
    threads = [threading.Thread(target=srv.run, daemon=True) for srv in servers]
    for t in threads:
        t.start()
    log.info("dev stack up: router http://127.0.0.1:8000  management http://127.0.0.1:8001")

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait()
    for srv in servers:
        srv.should_exit = True
    for t in threads:
        t.join(10)
    processor.stop()
    deployer.shutdown()
    pool.close()


if __name__ == "__main__":
    main()
