"""Alembic bootstrap for new and pre-migration ResolveFlow MySQL databases."""

import asyncio
from pathlib import Path

from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from resolveflow.business_mysql import mysql_url

BASELINE_REVISION = "20260730_0001"
LATEST_REVISION = "20260731_0003"
BASELINE_TABLES = frozenset(
    {
        "customers",
        "orders",
        "service_statuses",
        "tickets",
        "approvals",
        "refunds",
        "tool_executions",
        "resolutions",
    }
)


def _find_alembic_config() -> Path:
    candidates = (Path.cwd(), *Path(__file__).resolve().parents)
    for directory in candidates:
        candidate = directory / "alembic.ini"
        if candidate.exists():
            return candidate
    raise RuntimeError("Could not locate alembic.ini")


def migration_mode(table_names: set[str]) -> str:
    """Choose a safe bootstrap action without guessing about a partial schema."""
    present_business_tables = BASELINE_TABLES & table_names
    if "alembic_version" in table_names:
        return "upgrade"
    if not present_business_tables:
        return "upgrade"
    if present_business_tables == BASELINE_TABLES:
        return "stamp_baseline"
    missing = ", ".join(sorted(BASELINE_TABLES - present_business_tables))
    raise RuntimeError(
        "Refusing to migrate a partial unmanaged ResolveFlow schema. "
        f"Missing tables: {missing}"
    )


async def _table_names() -> set[str]:
    engine = create_async_engine(mysql_url(), poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            names = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).get_table_names()
            )
        return set(names)
    finally:
        await engine.dispose()


def _config() -> Config:
    return Config(str(_find_alembic_config()))


def upgrade_business_schema() -> None:
    """Bring MySQL to Alembic head, adopting the already-verified legacy schema once."""
    mode = migration_mode(asyncio.run(_table_names()))
    configuration = _config()
    if mode == "stamp_baseline":
        command.stamp(configuration, BASELINE_REVISION)
    command.upgrade(configuration, "head")
