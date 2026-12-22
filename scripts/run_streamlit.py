"""
Open the live camera preview in the browser.

Needs the preview extra: pip install -e ".[preview]"
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import privacy_guard.ui
from privacy_guard.utils import get_bundle_directory


def main() -> int:
    project_root = get_bundle_directory()

    streamlit_app = (
        Path(privacy_guard.ui.__file__).resolve().parent
        / "streamlit_app.py"
    )

    if not streamlit_app.is_file():
        print(
            f"Streamlit application was not found: "
            f"{streamlit_app}",
            file=sys.stderr,
        )
        return 1

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(streamlit_app),
        "--server.headless=false",
        "--browser.gatherUsageStats=false",
    ]

    try:
        return subprocess.call(
            command,
            cwd=project_root,
        )

    except KeyboardInterrupt:
        return 0

    except OSError as exc:
        print(
            f"Could not launch Streamlit: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
