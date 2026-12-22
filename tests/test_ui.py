"""Qt and Streamlit interface checks. Skipped when those are not installed."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from privacy_guard.configuration import Settings, load_settings  # noqa: E402
from privacy_guard.monitoring import MonitoringStatus  # noqa: E402
from privacy_guard.utils import get_user_config_path  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def test_settings_window_round_trip(qapp):
    from privacy_guard.ui.settings_window import SettingsWindow

    window = SettingsWindow()

    assert window._collect() == load_settings()

    window.camera_device_index.setValue(3)
    window.cooldown_seconds.setValue(9.0)
    window.start_with_windows.setChecked(True)

    saved_paths = []
    window.settings_saved.connect(saved_paths.append)
    window.save_settings()

    saved = load_settings(get_user_config_path())

    assert saved_paths == [str(get_user_config_path().resolve())]
    assert saved.camera.device_index == 3
    assert saved.intrusion.cooldown_seconds == 9.0
    assert saved.application.start_with_windows is True


def test_tray_menu_has_no_duplicate_entries(qapp):
    from privacy_guard.ui.tray_app import PrivacyGuardTrayApp

    tray = PrivacyGuardTrayApp(qapp, Settings())

    labels = [
        action.text()
        for action in tray.tray_menu.actions()
        if not action.isSeparator()
    ]

    assert len(labels) == len(set(labels))
    assert "Show status" in labels
    assert "Open data folder" in labels


def test_tray_reflects_service_status(qapp):
    from privacy_guard.ui.tray_app import PrivacyGuardTrayApp

    tray = PrivacyGuardTrayApp(qapp, Settings())
    snapshot = tray.service.get_snapshot()

    tray._update_tray_appearance(snapshot)

    assert snapshot.status == MonitoringStatus.STOPPED
    assert tray.status_action.text() == "Status: Paused"
    assert tray.start_action.isEnabled()
    assert not tray.pause_action.isEnabled()


def test_streamlit_preview_page_loads():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import privacy_guard.ui

    page = Path(privacy_guard.ui.__file__).parent / "streamlit_app.py"
    app = AppTest.from_file(str(page), default_timeout=60).run()

    assert not app.exception
    assert app.title[0].value == "Privacy Guard"
    assert "Press Start" in app.info[0].value


def test_only_one_copy_can_run(qapp):
    from privacy_guard.ui.tray_app import _acquire_single_instance_lock

    first = _acquire_single_instance_lock()
    second = _acquire_single_instance_lock()

    try:
        assert first is not None
        assert second is None
    finally:
        first.unlock()

    third = _acquire_single_instance_lock()
    assert third is not None
    third.unlock()


def test_broken_settings_file_is_shown_not_ignored(qapp, tmp_path, monkeypatch):
    from privacy_guard.ui import tray_app

    broken = tmp_path / "settings.yaml"
    broken.write_text("camera:\n  width: wide\n", encoding="utf-8")
    monkeypatch.setenv("PRIVACY_GUARD_CONFIG", str(broken))

    shown = []
    monkeypatch.setattr(
        tray_app.QMessageBox,
        "critical",
        lambda parent, title, text: shown.append(text),
    )

    assert tray_app.main() == 1
    assert "camera.width must be a whole number" in shown[0]
