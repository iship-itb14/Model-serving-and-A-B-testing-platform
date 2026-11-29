"""Environment-driven configuration shared by all services.

Every setting can be overridden with an environment variable prefixed ``MODELGATE_``
(e.g. ``MODELGATE_REDIS_URL``). Each service only reads the settings it needs.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MODELGATE_", extra="ignore")

    # --- infrastructure endpoints ---
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql://modelgate:modelgate@localhost:5432/modelgate"
    db_pool_min: int = 1
    db_pool_max: int = 5

    # Object storage root: gs://<bucket>/<prefix> on GCP, file:///path for local development.
    storage_root: str = "file:///tmp/modelgate-store"

    # --- messaging (Google Cloud Pub/Sub; set PUBSUB_EMULATOR_HOST for the local emulator) ---
    gcp_project: str = "modelgate-local"
    prediction_topic: str = "prediction-logs"
    feedback_topic: str = "feedback-logs"
    dead_letter_topic: str = "modelgate-dead-letter"
    prediction_subscription: str = "prediction-logs-consumer"
    feedback_subscription: str = "feedback-logs-consumer"

    # --- router ---
    # "block": permuted-block randomization (exact split per 100 requests); "random": independent draws.
    routing_strategy: Literal["block", "random"] = "block"
    # Must be identical on all router replicas so they share block permutations.
    routing_salt: str = ""
    upstream_timeout_s: float = 5.0
    upstream_max_connections: int = 200

    # --- management API / deployer ---
    deployer: Literal["kubernetes", "local"] = "kubernetes"
    k8s_namespace: str = "modelgate"
    serving_image: str = "modelgate-serving:latest"
    serving_service_account: str = "modelgate-serving"
    serving_cpu: str = "500m"
    serving_memory: str = "1Gi"
    # Serving autoscaling (proposal Layer 4 "with and without the autoscaler"): if max > 1, each
    # version also gets a HorizontalPodAutoscaler on CPU utilization.
    serving_min_replicas: int = 1
    serving_max_replicas: int = 1
    serving_target_cpu_percent: int = 70
    deploy_timeout_s: float = 300.0
    # Local deployer only: host the router uses to reach locally spawned serving processes.
    local_serving_host: str = "127.0.0.1"
    baseline_max_sample: int = 5000
    baseline_numeric_bins: int = 10

    # --- analytics ---
    management_url: str = "http://localhost:8001"
    drift_window_minutes: int = 30
    drift_min_samples: int = 200
    drift_alpha: float = 0.01
    drift_psi_threshold: float = 0.2
    ab_alpha: float = 0.05
    ab_min_samples_per_arm: int = 100
    auto_rollback: bool = False

    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
