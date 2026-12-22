from __future__ import annotations

import sys

import pytest

from privacy_guard.utils import autostart


class FakeKey:
    def __init__(self, path: str) -> None:
        self.path = path

    def __enter__(self) -> FakeKey:
        return self

    def __exit__(self, *exc_info) -> None:
        return None


class FakeWinreg:
    """In-memory stand-in for the winreg module."""

    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self) -> None:
        self.keys: set[str] = set()
        self.values: dict[tuple[str, str], str] = {}
        self.fail_writes = False

    def OpenKey(self, root, path, reserved, access):  # noqa: N802
        if path not in self.keys:
            raise FileNotFoundError(path)
        return FakeKey(path)

    def CreateKeyEx(self, root, path, reserved, access):  # noqa: N802
        self.keys.add(path)
        return FakeKey(path)

    def QueryValueEx(self, key, name):  # noqa: N802
        try:
            return self.values[(key.path, name)], self.REG_SZ
        except KeyError:
            raise FileNotFoundError(name) from None

    def SetValueEx(self, key, name, reserved, kind, value):  # noqa: N802
        if self.fail_writes:
            raise PermissionError("access denied")
        self.values[(key.path, name)] = value

    def DeleteValue(self, key, name):  # noqa: N802
        try:
            del self.values[(key.path, name)]
        except KeyError:
            raise FileNotFoundError(name) from None


def test_enable_and_disable_start_with_windows():
    registry = FakeWinreg()

    assert not autostart.is_autostart_enabled(registry)
    assert autostart.set_autostart(True, registry) is True
    assert autostart.get_registered_command(registry) == (
        autostart.build_launch_command()
    )

    # Enabling again changes nothing.
    assert autostart.set_autostart(True, registry) is False

    assert autostart.set_autostart(False, registry) is True
    assert not autostart.is_autostart_enabled(registry)
    assert autostart.set_autostart(False, registry) is False


def test_outdated_command_is_replaced():
    registry = FakeWinreg()
    registry.keys.add(autostart.RUN_KEY_PATH)
    registry.values[(autostart.RUN_KEY_PATH, autostart.RUN_VALUE_NAME)] = (
        '"C:\\old\\python.exe" -m privacy_guard'
    )

    assert autostart.set_autostart(True, registry) is True
    assert autostart.get_registered_command(registry) == (
        autostart.build_launch_command()
    )


def test_registry_errors_are_reported():
    registry = FakeWinreg()
    registry.fail_writes = True

    with pytest.raises(autostart.AutostartError, match="access denied"):
        autostart.set_autostart(True, registry)


def test_source_install_starts_the_package_without_a_console():
    command = autostart.build_launch_command()

    assert command.endswith(" -m privacy_guard")
    assert command.startswith('"')


def test_packaged_build_starts_its_own_executable(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    command = autostart.build_launch_command()

    assert "-m privacy_guard" not in command
    assert command.strip('"').lower().endswith(".exe")
