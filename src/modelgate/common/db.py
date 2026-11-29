"""PostgreSQL connection pool and schema migrations.

Migrations are the numbered ``*.sql`` files in ``modelgate/common/migrations``. They are applied in
order inside one transaction while holding a PostgreSQL advisory lock, so several services can start
at the same time and call ``migrate`` safely: exactly one applies, the others wait and then see the
recorded versions.
"""

from __future__ import annotations

import logging
from importlib import resources

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

_MIGRATION_LOCK_ID = 0x4D47_0001  # arbitrary constant ("MG" + 1)


def make_pool(dsn: str, min_size: int = 1, max_size: int = 5) -> ConnectionPool:
    pool = ConnectionPool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        kwargs={"row_factory": dict_row},
        open=False,
    )
    pool.open(wait=True, timeout=30)
    return pool


def _migration_files() -> list[tuple[int, str, str]]:
    files = []
    for entry in resources.files("modelgate.common.migrations").iterdir():
        name = entry.name
        if name.endswith(".sql"):
            files.append((int(name.split("_", 1)[0]), name, entry.read_text(encoding="utf-8")))
    return sorted(files)


def migrate(dsn: str) -> list[str]:
    """Apply pending migrations. Returns the names that were applied by this call."""
    applied: list[str] = []
    with psycopg.connect(dsn, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_ID,))
            cur.execute(
                """CREATE TABLE IF NOT EXISTS schema_migrations (
                       version INTEGER PRIMARY KEY,
                       name TEXT NOT NULL,
                       applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"""
            )
            cur.execute("SELECT version FROM schema_migrations")
            done = {row[0] for row in cur.fetchall()}
            for version, name, sql in _migration_files():
                if version in done:
                    continue
                log.info("applying migration", extra={"migration": name})
                cur.execute(sql)
                cur.execute("INSERT INTO schema_migrations (version, name) VALUES (%s, %s)", (version, name))
                applied.append(name)
        conn.commit()
    return applied


if __name__ == "__main__":  # python -m modelgate.common.db
    from modelgate.common.config import get_settings
    from modelgate.common.logging import configure_logging

    configure_logging("migrate")
    print(migrate(get_settings().database_url))
