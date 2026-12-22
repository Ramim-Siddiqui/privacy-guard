from __future__ import annotations

import logging
import platform
import threading
import time
from dataclasses import dataclass

try:
    import pythoncom
    import win32com.client
except ImportError:
    pythoncom = None
    win32com = None


logger = logging.getLogger(__name__)


class WindowsDesktopError(RuntimeError):
    """Raised when Windows cannot display the desktop."""


@dataclass(slots=True, frozen=True)
class DesktopActionResult:
    success: bool
    action: str
    timestamp: float
    message: str


class WindowsDesktop:
    """
    Windows-specific controller for displaying the desktop.

    It uses the Windows Shell `MinimizeAll` action. Unlike Win + D,
    MinimizeAll does not toggle minimized windows back into view when
    accidentally executed more than once.
    """

    def __init__(
        self,
        minimum_action_interval: float = 1.0,
    ) -> None:
        if minimum_action_interval < 0:
            raise ValueError(
                "minimum_action_interval cannot be negative."
            )

        self.minimum_action_interval = minimum_action_interval

        self._lock = threading.Lock()
        self._last_action_at: float | None = None

    @property
    def is_windows(self) -> bool:
        return platform.system() == "Windows"

    @property
    def is_available(self) -> bool:
        return (
            self.is_windows
            and pythoncom is not None
            and win32com is not None
        )

    def show_desktop(self) -> DesktopActionResult:
        """
        Minimize all ordinary application windows and show the desktop.

        Returns:
            DesktopActionResult describing whether the action succeeded.

        Raises:
            WindowsDesktopError:
                If the platform is unsupported, pywin32 is unavailable,
                or Windows rejects the action.
        """
        timestamp = time.time()

        if not self.is_windows:
            raise WindowsDesktopError(
                "The desktop privacy action is only supported on Windows."
            )

        if pythoncom is None or win32com is None:
            raise WindowsDesktopError(
                "pywin32 is not installed. Install it with: "
                "pip install pywin32"
            )

        with self._lock:
            if self._is_rate_limited(timestamp):
                return DesktopActionResult(
                    success=False,
                    action="show_desktop",
                    timestamp=timestamp,
                    message=(
                        "Desktop action ignored because it was executed "
                        "too recently."
                    ),
                )

            self._minimize_all_windows()
            self._last_action_at = timestamp

        logger.info("Windows desktop displayed successfully.")

        return DesktopActionResult(
            success=True,
            action="show_desktop",
            timestamp=timestamp,
            message="All application windows were minimized.",
        )

    def _minimize_all_windows(self) -> None:
        com_initialized = False

        try:
            # Each background thread that uses COM must initialize it
            # independently.
            pythoncom.CoInitialize()
            com_initialized = True

            shell = win32com.client.Dispatch(
                "Shell.Application"
            )

            shell.MinimizeAll()

        except Exception as exc:
            logger.exception(
                "Windows failed to minimize application windows."
            )

            raise WindowsDesktopError(
                f"Could not display the Windows desktop: {exc}"
            ) from exc

        finally:
            if com_initialized:
                pythoncom.CoUninitialize()

    def _is_rate_limited(self, timestamp: float) -> bool:
        if self._last_action_at is None:
            return False

        return (
            timestamp - self._last_action_at
            < self.minimum_action_interval
        )

    def reset_rate_limit(self) -> None:
        with self._lock:
            self._last_action_at = None
