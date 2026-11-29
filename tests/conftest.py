"""Shared fixtures.

Component and e2e tests need PostgreSQL and Redis (Layer 2: "stand-ins" instead of Cloud SQL and
Memorystore). Point them elsewhere with:
    MODELGATE_TEST_PG_ADMIN_URL  (default postgresql://modelgate:modelgate@localhost:5432/postgres)
    MODELGATE_TEST_REDIS_URL     (default redis://localhost:6379/15)
`docker compose up -d postgres redis` provides both. Tests are skipped if they are unreachable.
Each test session creates its own throwaway database and drops it afterwards.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))  # make tests/fakes.py importable

PG_ADMIN = os.environ.get("MODELGATE_TEST_PG_ADMIN_URL",
                          "postgresql://modelgate:modelgate@localhost:5432/postgres")
REDIS_URL = os.environ.get("MODELGATE_TEST_REDIS_URL", "redis://localhost:6379/15")
ARTIFACTS = ROOT / "artifacts"

TABLES = ["drift_reports", "ab_results", "split_changes", "feedback", "predictions",
          "training_baselines", "models"]


def _pg_available() -> bool:
    try:
        import psycopg

        with psycopg.connect(PG_ADMIN, connect_timeout=2):
            return True
    except Exception:  # noqa: BLE001
        return False


def _redis_available() -> bool:
    try:
        import redis

        return bool(redis.Redis.from_url(REDIS_URL, socket_connect_timeout=2).ping())
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="session")
def infra() -> None:
    if not (_pg_available() and _redis_available()):
        pytest.skip("PostgreSQL and Redis are required (docker compose up -d postgres redis)")


@pytest.fixture(scope="session")
def database_url(infra) -> str:
    import psycopg

    name = f"modelgate_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(PG_ADMIN, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    base = PG_ADMIN.rsplit("/", 1)[0]
    url = f"{base}/{name}"
    from modelgate.common.db import migrate

    migrate(url)
    yield url
    with psycopg.connect(PG_ADMIN, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture
def clean_db(database_url: str) -> str:
    import psycopg

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("TRUNCATE " + ", ".join(TABLES) + " RESTART IDENTITY CASCADE")
    return database_url


@pytest.fixture
def pool(clean_db: str):
    from modelgate.common.db import make_pool

    p = make_pool(clean_db, 1, 4)
    yield p
    p.close()


@pytest.fixture
def redis_client(infra):
    import redis

    r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    r.flushdb()
    yield r
    r.flushdb()
    r.close()


@pytest.fixture
def settings(clean_db: str, tmp_path: Path):
    from modelgate.common.config import Settings

    return Settings(
        database_url=clean_db,
        redis_url=REDIS_URL,
        storage_root=f"file://{tmp_path / 'store'}",
        deployer="local",
        deploy_timeout_s=60,
        log_level="WARNING",
        drift_min_samples=100,
        ab_min_samples_per_arm=50,
    )


@pytest.fixture(scope="session")
def artifacts() -> Path:
    needed = ["churn_v1.joblib", "churn_v2.joblib", "churn_v1.onnx", "training_sample.csv", "replay_set.csv",
              "offline_report.json"]
    if not all((ARTIFACTS / n).exists() for n in needed):
        pytest.skip("run `python scripts/train_models.py` first to create artifacts/")
    return ARTIFACTS
