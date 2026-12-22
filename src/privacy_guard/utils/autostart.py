"""
Start Privacy Guard when the user signs in to Windows.

The app registers itself under the current user's Run key:

    HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Run

This needs no administrator rights and affects only the current user.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import ModuleType

from privacy_guard.utils.paths import APPLICATION_NAME, is_frozen

logger = logging.getLogger(__name__)

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE_NAME = APPLICATION_NAME


class AutostartError(RuntimeError):
    """Raised when the Windows startup entry cannot be changed."""


def build_launch_command() -> str:
    """
    Return the command Windows runs at sign-in.

    A packaged build starts its own executable. A source install starts
    the package with pythonw.exe so that no console window appears.
    """
    executable = Path(sys.executable).resolve()

    if is_frozen():
        return f'"{executable}"'

    windowless = executable.with_name("pythonw.exe")
    interpreter = windowless if windowless.is_file() else executable

    return f'"{interpreter}" -m privacy_guard'


def _registry(registry: ModuleType | None) -> ModuleType | None:
    if registry is not None:
        return registry

    if sys.platform != "win32":
        return None

    import winreg

    return winreg


def get_registered_command(
    registry: ModuleType | None = None,
) -> str | None:
    """Return the registered startup command, or None if there is none."""
    winreg = _registry(registry)

    if winreg is None:
        return None

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            RUN_KEY_PATH,
            0,
            winreg.KEY_READ,
        ) as key:
            value, _ = winreg.QueryValueEx(key, RUN_VALUE_NAME)

    except FileNotFoundError:
        return None

    except OSError as exc:
        raise AutostartError(
            f"Could not read the Windows startup entry: {exc}"
        ) from exc

    return str(value)


def is_autostart_enabled(
    registry: ModuleType | None = None,
) -> bool:
    return get_registered_command(registry) is not None


def set_autostart(
    enabled: bool,
    registry: ModuleType | None = None,
) -> bool:
    """
    Add or remove the Windows startup entry.

    Returns True when the registry was changed. Outside Windows this
    does nothing and returns False.
    """
    winreg = _registry(registry)

    if winreg is None:
        logger.info(
            "Start with Windows is only available on Windows."
        )
        return False

    command = build_launch_command()
    current = get_registered_command(winreg)

    if enabled and current == command:
        return False

    if not enabled and current is None:
        return False

    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            RUN_KEY_PATH,
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            if enabled:
                winreg.SetValueEx(
                    key,
                    RUN_VALUE_NAME,
                    0,
                    winreg.REG_SZ,
                    command,
                )
            else:
                winreg.DeleteValue(key, RUN_VALUE_NAME)

    except FileNotFoundError:
        return False

    except OSError as exc:
        raise AutostartError(
            f"Could not change the Windows startup entry: {exc}"
        ) from exc

    if enabled:
        logger.info("Registered Windows startup command: %s", command)
    else:
        logger.info("Removed the Windows startup entry.")

    return True
