from __future__ import annotations

import logging
import platform
import threading
import time
from dataclasses import dataclass
from enum import Enum

from privacy_guard.configuration.settings import PrivacySettings
from privacy_guard.detection.intrusion_detector import (
    IntrusionEvent,
    IntrusionResult,
)
from privacy_guard.privacy.windows_desktop import (
    DesktopActionResult,
    WindowsDesktop,
    WindowsDesktopError,
)


logger = logging.getLogger(__name__)


class PrivacyActionStatus(str, Enum):
    IDLE = "idle"
    EXECUTED = "executed"
    DUPLICATE = "duplicate"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(slots=True, frozen=True)
class PrivacyActionResult:
    status: PrivacyActionStatus
    executed: bool
    timestamp: float
    message: str

    intrusion_event: IntrusionEvent | None = None
    desktop_result: DesktopActionResult | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return (
            self.executed
            and self.status == PrivacyActionStatus.EXECUTED
        )

    @property
    def failed(self) -> bool:
        return self.status == PrivacyActionStatus.FAILED


class PrivacyController:
    """
    Execute the configured privacy action for intrusion events.

    Responsibilities:

    - Ignore results that do not request a trigger.
    - Prevent duplicate processing of the same event.
    - Execute the configured Windows desktop action.
    - Optionally play a short notification sound.
    - Convert operating-system errors into safe result objects.
    """

    def __init__(
        self,
        settings: PrivacySettings,
        desktop: WindowsDesktop | None = None,
    ) -> None:
        self.settings = settings
        self.desktop = desktop or WindowsDesktop()

        self._lock = threading.Lock()
        self._last_event_key: tuple[int, float] | None = None
        self._last_action_result: PrivacyActionResult | None = None

        self._validate_action()

    @property
    def last_action_result(
        self,
    ) -> PrivacyActionResult | None:
        return self._last_action_result

    def handle(
        self,
        intrusion_result: IntrusionResult,
    ) -> PrivacyActionResult:
        """
        Process one intrusion decision.

        The Windows action is executed only when the intrusion result has
        `should_trigger=True` and contains an intrusion event.
        """
        timestamp = time.time()

        if not intrusion_result.should_trigger:
            return PrivacyActionResult(
                status=PrivacyActionStatus.IDLE,
                executed=False,
                timestamp=timestamp,
                message="No privacy action was requested.",
                intrusion_event=intrusion_result.event,
            )

        event = intrusion_result.event

        if event is None:
            result = PrivacyActionResult(
                status=PrivacyActionStatus.FAILED,
                executed=False,
                timestamp=timestamp,
                message=(
                    "The intrusion result requested an action but did "
                    "not contain an intrusion event."
                ),
                error="Missing intrusion event.",
            )

            self._last_action_result = result
            logger.error(result.message)
            return result

        event_key = self._event_key(event)

        with self._lock:
            if event_key == self._last_event_key:
                result = PrivacyActionResult(
                    status=PrivacyActionStatus.DUPLICATE,
                    executed=False,
                    timestamp=timestamp,
                    message=(
                        "This intrusion event was already processed."
                    ),
                    intrusion_event=event,
                )

                self._last_action_result = result
                return result

            # Mark the event before invoking Windows. This prevents two
            # threads from executing the same event simultaneously.
            self._last_event_key = event_key

            result = self._execute_action(
                event=event,
                timestamp=timestamp,
            )

            self._last_action_result = result
            return result

    def _execute_action(
        self,
        event: IntrusionEvent,
        timestamp: float,
    ) -> PrivacyActionResult:
        action = self.settings.action.lower().strip()

        if platform.system() != "Windows":
            message = (
                "Privacy action was not executed because this "
                "application is not running on Windows."
            )

            logger.warning(message)

            return PrivacyActionResult(
                status=PrivacyActionStatus.UNSUPPORTED,
                executed=False,
                timestamp=timestamp,
                message=message,
                intrusion_event=event,
            )

        try:
            if action == "show_desktop":
                desktop_result = self.desktop.show_desktop()
            else:
                raise ValueError(
                    f"Unsupported privacy action: {action}"
                )

            if not desktop_result.success:
                return PrivacyActionResult(
                    status=PrivacyActionStatus.DUPLICATE,
                    executed=False,
                    timestamp=timestamp,
                    message=desktop_result.message,
                    intrusion_event=event,
                    desktop_result=desktop_result,
                )

            if self.settings.play_sound:
                self._play_notification_sound()

            message = (
                f"Privacy action executed for person track "
                f"{event.track_id}."
            )

            logger.warning(message)

            return PrivacyActionResult(
                status=PrivacyActionStatus.EXECUTED,
                executed=True,
                timestamp=timestamp,
                message=message,
                intrusion_event=event,
                desktop_result=desktop_result,
            )

        except WindowsDesktopError as exc:
            logger.exception(
                "The Windows privacy action failed."
            )

            return PrivacyActionResult(
                status=PrivacyActionStatus.FAILED,
                executed=False,
                timestamp=timestamp,
                message="Windows could not display the desktop.",
                intrusion_event=event,
                error=str(exc),
            )

        except Exception as exc:
            logger.exception(
                "An unexpected privacy action error occurred."
            )

            return PrivacyActionResult(
                status=PrivacyActionStatus.FAILED,
                executed=False,
                timestamp=timestamp,
                message=(
                    "An unexpected error occurred while executing "
                    "the privacy action."
                ),
                intrusion_event=event,
                error=str(exc),
            )

    @staticmethod
    def _event_key(
        event: IntrusionEvent,
    ) -> tuple[int, float]:
        return event.track_id, event.triggered_at

    @staticmethod
    def _play_notification_sound() -> None:
        """
        Play the standard Windows notification sound.

        Failure to play a sound does not fail the desktop action.
        """
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            logger.warning(
                "The notification sound could not be played.",
                exc_info=True,
            )

    def _validate_action(self) -> None:
        supported_actions = {"show_desktop"}
        action = self.settings.action.lower().strip()

        if action not in supported_actions:
            raise ValueError(
                f"Unsupported privacy action '{action}'. "
                f"Supported actions: "
                f"{', '.join(sorted(supported_actions))}."
            )

    def reset(self) -> None:
        with self._lock:
            self._last_event_key = None
            self._last_action_result = None
            self.desktop.reset_rate_limit()

        logger.info("Privacy controller reset.")