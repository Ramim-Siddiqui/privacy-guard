from __future__ import annotations

import os
import sys
from pathlib import Path


APPLICATION_NAME = "Privacy Guard"
PACKAGE_NAME = "privacy_guard"


def is_frozen() -> bool:
    """
    Return True when running as a packaged executable.

    PyInstaller sets sys.frozen and sys._MEIPASS when executing a
    bundled application.
    """
    return bool(
        getattr(sys, "frozen", False)
        and hasattr(sys, "_MEIPASS")
    )


def get_bundle_directory() -> Path:
    """
    Return the directory containing bundled read-only resources.

    Development:
        The project root directory.

    PyInstaller:
        The temporary extraction directory represented by sys._MEIPASS.
    """
    if is_frozen():
        return Path(sys._MEIPASS).resolve()

    return Path(__file__).resolve().parents[3]


def get_executable_directory() -> Path:
    """
    Return the directory containing the executable or project.

    This location should not generally be used for runtime data because
    an installed application may not have write permission there.
    """
    if is_frozen():
        return Path(sys.executable).resolve().parent

    return get_bundle_directory()


def get_user_data_directory() -> Path:
    """
    Return the writable, per-user application directory.

    Windows:
        %LOCALAPPDATA%/Privacy Guard

    Other operating systems:
        ~/.privacy_guard

    The environment variable PRIVACY_GUARD_DATA_DIR can override this
    location for development and testing.
    """
    override = os.getenv("PRIVACY_GUARD_DATA_DIR")

    if override:
        return Path(override).expanduser().resolve()

    if sys.platform == "win32":
        local_app_data = os.getenv("LOCALAPPDATA")

        if local_app_data:
            return (
                Path(local_app_data)
                / APPLICATION_NAME
            ).resolve()

        return (
            Path.home()
            / "AppData"
            / "Local"
            / APPLICATION_NAME
        ).resolve()

    return (
        Path.home()
        / f".{PACKAGE_NAME}"
    ).resolve()


def get_config_path() -> Path:
    """
    Return the active YAML configuration path.

    Resolution order:

    1. PRIVACY_GUARD_CONFIG environment variable
    2. User configuration directory
    3. Bundled project configuration
    """
    override = os.getenv("PRIVACY_GUARD_CONFIG")

    if override:
        return Path(override).expanduser().resolve()

    user_config = (
        get_user_data_directory()
        / "config"
        / "settings.yaml"
    )

    if user_config.exists():
        return user_config

    return (
        get_bundle_directory()
        / "config"
        / "settings.yaml"
    )


def get_bundled_config_path() -> Path:
    return (
        get_bundle_directory()
        / "config"
        / "settings.yaml"
    )


def get_user_config_path() -> Path:
    return (
        get_user_data_directory()
        / "config"
        / "settings.yaml"
    )


def get_assets_directory() -> Path:
    return get_bundle_directory() / "assets"


def get_icons_directory() -> Path:
    return get_assets_directory() / "icons"


def get_models_directory() -> Path:
    """
    Return the writable model directory.

    Downloaded model weights are runtime data, so they are kept in the
    user's application directory instead of the executable bundle.
    """
    return get_user_data_directory() / "models"


def get_logs_directory() -> Path:
    return get_user_data_directory() / "logs"


def get_snapshots_directory() -> Path:
    return get_user_data_directory() / "snapshots"


def get_log_path(
    filename: str = "privacy_guard.log",
) -> Path:
    return get_logs_directory() / filename


def get_icon_path(filename: str) -> Path:
    return get_icons_directory() / filename


def get_model_path(filename: str) -> Path:
    return get_models_directory() / filename


def ensure_runtime_directories() -> None:
    """
    Create all writable directories required by the application.
    """
    directories = (
        get_user_data_directory(),
        get_user_config_path().parent,
        get_models_directory(),
        get_logs_directory(),
        get_snapshots_directory(),
    )

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def describe_paths() -> dict[str, str]:
    """
    Return resolved paths for diagnostics and the settings interface.
    """
    return {
        "bundle_directory": str(get_bundle_directory()),
        "executable_directory": str(
            get_executable_directory()
        ),
        "user_data_directory": str(
            get_user_data_directory()
        ),
        "config_path": str(get_config_path()),
        "assets_directory": str(get_assets_directory()),
        "icons_directory": str(get_icons_directory()),
        "models_directory": str(get_models_directory()),
        "logs_directory": str(get_logs_directory()),
        "snapshots_directory": str(
            get_snapshots_directory()
        ),
    }