import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

from resolveflow.migrations import BASELINE_TABLES, LATEST_REVISION, migration_mode


def test_empty_database_runs_upgrade() -> None:
    assert migration_mode(set()) == "upgrade"


def test_alembic_managed_database_runs_upgrade() -> None:
    assert migration_mode({"alembic_version"}) == "upgrade"


def test_complete_legacy_schema_is_adopted_at_baseline() -> None:
    assert migration_mode(set(BASELINE_TABLES)) == "stamp_baseline"


def test_partial_legacy_schema_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="partial unmanaged"):
        migration_mode({"customers", "orders"})


def test_repository_has_expected_alembic_head() -> None:
    scripts = ScriptDirectory.from_config(Config("alembic.ini"))

    assert scripts.get_current_head() == LATEST_REVISION
