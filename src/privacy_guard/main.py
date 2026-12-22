from __future__ import annotations

import sys

from privacy_guard.ui.tray_app import main as run_tray_application


def main() -> int:
    """
    Start Privacy Guard as a Windows system-tray application.

    The tray application is responsible for:

    - Loading and validating settings
    - Configuring shared logging
    - Starting camera monitoring
    - Executing desktop privacy actions
    - Releasing resources during shutdown
    """
    try:
        return run_tray_application()

    except KeyboardInterrupt:
        return 0

    except Exception as exc:
        print(
            f"Privacy Guard could not start: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
