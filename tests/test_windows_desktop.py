from __future__ import annotations

from types import SimpleNamespace

import pytest

from privacy_guard.privacy import WindowsDesktop, WindowsDesktopError
from privacy_guard.privacy import windows_desktop as desktop_module


class FakeShell:
    def __init__(self) -> None:
        self.minimize_calls = 0

    def MinimizeAll(self) -> None:  # noqa: N802 - Windows COM method name
        self.minimize_calls += 1


@pytest.fixture
def fake_windows(monkeypatch):
    """Replace COM so the tests never minimize real windows."""
    shell = FakeShell()
    com_calls = []

    fake_pythoncom = SimpleNamespace(
        CoInitialize=lambda: com_calls.append("init"),
        CoUninitialize=lambda: com_calls.append("uninit"),
    )
    fake_win32com = SimpleNamespace(
        client=SimpleNamespace(Dispatch=lambda name: shell),
    )

    monkeypatch.setattr(desktop_module, "pythoncom", fake_pythoncom)
    monkeypatch.setattr(desktop_module, "win32com", fake_win32com)
    monkeypatch.setattr(desktop_module.platform, "system", lambda: "Windows")

    return shell, com_calls


def test_show_desktop_minimizes_windows(fake_windows):
    shell, com_calls = fake_windows

    result = WindowsDesktop().show_desktop()

    assert result.success
    assert shell.minimize_calls == 1
    assert com_calls == ["init", "uninit"]


def test_repeated_calls_are_rate_limited(fake_windows):
    shell, _ = fake_windows
    desktop = WindowsDesktop(minimum_action_interval=60.0)

    first = desktop.show_desktop()
    second = desktop.show_desktop()
    desktop.reset_rate_limit()
    third = desktop.show_desktop()

    assert (first.success, second.success, third.success) == (True, False, True)
    assert shell.minimize_calls == 2


def test_com_errors_are_wrapped(fake_windows, monkeypatch):
    def broken_dispatch(name):
        raise OSError("no shell")

    monkeypatch.setattr(
        desktop_module.win32com.client,
        "Dispatch",
        broken_dispatch,
    )

    with pytest.raises(WindowsDesktopError, match="no shell"):
        WindowsDesktop().show_desktop()


def test_missing_pywin32_is_reported(monkeypatch):
    monkeypatch.setattr(desktop_module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(desktop_module, "pythoncom", None)
    monkeypatch.setattr(desktop_module, "win32com", None)

    desktop = WindowsDesktop()

    assert not desktop.is_available

    with pytest.raises(WindowsDesktopError, match="pywin32"):
        desktop.show_desktop()


def test_other_operating_systems_are_rejected(monkeypatch):
    monkeypatch.setattr(desktop_module.platform, "system", lambda: "Linux")

    with pytest.raises(WindowsDesktopError, match="only supported on Windows"):
        WindowsDesktop().show_desktop()


def test_negative_interval_is_rejected():
    with pytest.raises(ValueError):
        WindowsDesktop(minimum_action_interval=-1)
