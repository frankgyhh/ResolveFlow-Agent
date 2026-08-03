import pytest

from core import settings
from schema.models import FakeModelName


@pytest.fixture(autouse=True)
def force_offline_model_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from spending tokens when a developer has a real key configured."""
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "DEFAULT_MODEL", FakeModelName.FAKE)
    monkeypatch.setattr(settings, "USE_FAKE_MODEL", True)
