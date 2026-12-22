from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolated_data_directory(tmp_path, monkeypatch):
    """
    Keep every test away from the real %LOCALAPPDATA%\\Privacy Guard.

    Settings, logs, models and snapshots all go to a temporary folder.
    """
    data_directory = tmp_path / "privacy-guard-data"
    monkeypatch.setenv("PRIVACY_GUARD_DATA_DIR", str(data_directory))
    monkeypatch.delenv("PRIVACY_GUARD_CONFIG", raising=False)
    return data_directory
