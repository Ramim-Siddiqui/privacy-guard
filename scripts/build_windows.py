"""
Build a Windows version of Privacy Guard with PyInstaller.

Run from the project root after `pip install -e ".[build]"`:

    python scripts/build_windows.py

The output is a folder, dist/PrivacyGuard, containing PrivacyGuard.exe.
A folder build starts much faster than a single-file build, which would
unpack PyTorch to a temporary folder on every launch.

Licensing: the build bundles Ultralytics, which is AGPL-3.0. Sharing the
built app with other people requires following the AGPL or holding an
Ultralytics Enterprise License.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

from privacy_guard.utils import (
    get_bundle_directory,
    get_bundled_config_path,
    get_icons_directory,
)

APPLICATION_NAME = "PrivacyGuard"


def main() -> int:
    if platform.system() != "Windows":
        print(
            "The Windows executable must be built on Windows.",
            file=sys.stderr,
        )
        return 1

    project_root = get_bundle_directory()
    config_path = get_bundled_config_path()
    icons_directory = get_icons_directory()

    entry_script = (
        project_root
        / "src"
        / "privacy_guard"
        / "main.py"
    )

    application_icon = (
        icons_directory
        / "tray_active.ico"
    )

    if not entry_script.is_file():
        print(
            f"Application entry file was not found: "
            f"{entry_script}",
            file=sys.stderr,
        )
        return 1

    if not config_path.is_file():
        print(
            f"Configuration file was not found: "
            f"{config_path}",
            file=sys.stderr,
        )
        return 1

    build_directory = project_root / "build"
    distribution_directory = project_root / "dist"

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        APPLICATION_NAME,
        "--paths",
        str(project_root / "src"),
        "--distpath",
        str(distribution_directory),
        "--workpath",
        str(build_directory / "pyinstaller"),
        "--specpath",
        str(build_directory),
        "--collect-all",
        "ultralytics",
        "--collect-submodules",
        "win32com",
        "--hidden-import",
        "pythoncom",
        "--hidden-import",
        "pywintypes",
        "--add-data",
        windows_add_data(
            source=config_path,
            destination="config",
        ),
        "--add-data",
        windows_add_data(
            source=icons_directory,
            destination="assets/icons",
        ),
    ]

    if application_icon.is_file():
        command.extend(
            [
                "--icon",
                str(application_icon),
            ]
        )
    else:
        print(
            "Warning: tray_active.ico was not found. "
            "The executable will use the default icon."
        )

    command.append(str(entry_script))

    print("Building Privacy Guard Windows executable...")
    print(f"Project root: {project_root}")
    print(f"Output directory: {distribution_directory}")

    try:
        completed = subprocess.run(
            command,
            cwd=project_root,
            check=False,
        )

    except OSError as exc:
        print(
            f"Could not start PyInstaller: {exc}",
            file=sys.stderr,
        )
        return 1

    if completed.returncode != 0:
        print(
            "PyInstaller failed. Review the build output above.",
            file=sys.stderr,
        )
        return completed.returncode

    executable_path = (
        distribution_directory
        / APPLICATION_NAME
        / f"{APPLICATION_NAME}.exe"
    )

    if not executable_path.is_file():
        print(
            "PyInstaller completed, but the expected executable "
            f"was not found: {executable_path}",
            file=sys.stderr,
        )
        return 1

    print("Build completed successfully.")
    print(f"Executable: {executable_path}")

    return 0


def windows_add_data(
    source: Path,
    destination: str,
) -> str:
    """
    Format a PyInstaller --add-data value for Windows.

    Windows uses a semicolon between source and destination.
    """
    return f"{source};{destination}"


if __name__ == "__main__":
    raise SystemExit(main())
