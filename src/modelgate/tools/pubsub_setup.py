"""Create ModelGate's Pub/Sub topics and subscriptions (idempotent).

Used against the local emulator in Docker Compose (``PUBSUB_EMULATOR_HOST`` set). On GCP,
``infra/gcp/setup.sh`` creates the same resources with gcloud, plus the IAM grants the dead-letter
policy needs.

Topics:        prediction-logs, feedback-logs, modelgate-dead-letter
Subscriptions: prediction-logs-consumer, feedback-logs-consumer (ack deadline 60 s, dead-letter after
               5 delivery attempts), dead-letter-inspect (to read dead-lettered messages)
"""

from __future__ import annotations

import logging
import time

from google.api_core import exceptions as gexc

from modelgate.common.config import get_settings
from modelgate.common.logging import configure_logging

log = logging.getLogger("modelgate.pubsub_setup")


def setup(project: str, prediction_topic: str, feedback_topic: str, dlq_topic: str,
          prediction_sub: str, feedback_sub: str) -> None:
    from google.cloud import pubsub_v1

    pub = pubsub_v1.PublisherClient()
    sub = pubsub_v1.SubscriberClient()
    for t in (prediction_topic, feedback_topic, dlq_topic):
        try:
            pub.create_topic(name=pub.topic_path(project, t))
            log.info("created topic", extra={"topic": t})
        except gexc.AlreadyExists:
            pass
    dlq_path = pub.topic_path(project, dlq_topic)
    pairs = ((prediction_sub, prediction_topic), (feedback_sub, feedback_topic), ("dead-letter-inspect", dlq_topic))
    for s, t in pairs:
        req = {"name": sub.subscription_path(project, s), "topic": pub.topic_path(project, t),
               "ack_deadline_seconds": 60}
        if t != dlq_topic:
            req["dead_letter_policy"] = {"dead_letter_topic": dlq_path, "max_delivery_attempts": 5}
        try:
            sub.create_subscription(request=req)
            log.info("created subscription", extra={"subscription": s})
        except gexc.AlreadyExists:
            pass
    sub.close()


def main() -> None:
    s = get_settings()
    configure_logging("pubsub-setup", s.log_level)
    for attempt in range(30):  # the emulator takes a few seconds to come up
        try:
            setup(s.gcp_project, s.prediction_topic, s.feedback_topic, s.dead_letter_topic,
                  s.prediction_subscription, s.feedback_subscription)
            return
        except (gexc.ServiceUnavailable, gexc.RetryError):
            log.info("pubsub not ready, retrying", extra={"attempt": attempt})
            time.sleep(2)
    raise SystemExit("Pub/Sub unavailable")


if __name__ == "__main__":
    main()
