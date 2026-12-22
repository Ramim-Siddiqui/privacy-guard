from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from privacy_guard.camera import (
    CameraError,
    CameraFrame,
    CameraManager,
)
from privacy_guard.configuration import Settings
from privacy_guard.detection import (
    DetectionResult,
    IntrusionDetector,
    IntrusionResult,
    PersonDetector,
    PersonDetectorError,
    PersonTracker,
    TrackingResult,
)
from privacy_guard.monitoring.detection_state import (
    MonitoringSnapshot,
    MonitoringStatus,
)
from privacy_guard.privacy import (
    PrivacyActionResult,
    PrivacyController,
)
from privacy_guard.utils.paths import get_snapshots_directory

logger = logging.getLogger(__name__)


StateCallback = Callable[[MonitoringSnapshot], None]
FrameCallback = Callable[
    [
        CameraFrame,
        DetectionResult,
        TrackingResult,
        IntrusionResult,
    ],
    None,
]


class MonitoringServiceError(RuntimeError):
    """Raised when the monitoring service cannot operate."""


class MonitoringService:
    """
    Run the complete Privacy Guard pipeline.

    The service can run:

    - In the current thread with `run()`.
    - In a background thread with `start()`.

    Only the monitoring service should access the camera. User interfaces
    should receive frames through `frame_callback` or inspect snapshots
    through `get_snapshot()`.
    """

    def __init__(
        self,
        settings: Settings,
        camera: CameraManager | None = None,
        person_detector: PersonDetector | None = None,
        person_tracker: PersonTracker | None = None,
        intrusion_detector: IntrusionDetector | None = None,
        privacy_controller: PrivacyController | None = None,
        state_callback: StateCallback | None = None,
        frame_callback: FrameCallback | None = None,
        snapshot_directory: str | Path | None = None,
    ) -> None:
        self.settings = settings

        self.camera = camera or CameraManager(settings.camera)
        self.person_detector = person_detector or PersonDetector(
            settings.detection
        )
        self.person_tracker = person_tracker or PersonTracker(
            settings.tracking
        )
        self.intrusion_detector = (
            intrusion_detector
            or IntrusionDetector(settings.intrusion)
        )
        self.privacy_controller = (
            privacy_controller
            or PrivacyController(settings.privacy)
        )

        self.state_callback = state_callback
        self.frame_callback = frame_callback

        self.snapshot_directory = (
            Path(snapshot_directory)
            .expanduser()
            .resolve()
            if snapshot_directory is not None
            else get_snapshots_directory()
        )

        self._state_lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._stop_event = threading.Event()

        self._thread: threading.Thread | None = None

        self._status = MonitoringStatus.STOPPED
        self._started_at: float | None = None
        self._updated_at: float | None = None

        self._captured_frames = 0
        self._processed_frames = 0
        self._privacy_actions = 0

        self._latest_detection: DetectionResult | None = None
        self._latest_tracking: TrackingResult | None = None
        self._latest_intrusion: IntrusionResult | None = None
        self._latest_privacy_action: (
            PrivacyActionResult | None
        ) = None

        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._status in {
                MonitoringStatus.STARTING,
                MonitoringStatus.RUNNING,
            }

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def start(self) -> None:
        """
        Start monitoring in a daemon background thread.
        """
        with self._lifecycle_lock:
            if self.is_running:
                logger.info(
                    "Monitoring service is already running."
                )
                return

            if self._thread is not None and self._thread.is_alive():
                raise MonitoringServiceError(
                    "The previous monitoring thread is still active."
                )

            self._prepare_for_start()
            self._set_status(MonitoringStatus.STARTING)

            self._thread = threading.Thread(
                target=self.run,
                name="privacy-guard-monitor",
                daemon=True,
            )

            self._thread.start()

    def run(self) -> None:
        """
        Run monitoring in the current thread.

        Use `start()` instead when background execution is required.
        """
        if (
            self.is_running
            and self._thread is not None
            and threading.current_thread() is not self._thread
        ):
            raise MonitoringServiceError(
                "Monitoring is already running in another thread."
            )

        if self._status == MonitoringStatus.STOPPED:
            self._prepare_for_start()
            self._set_status(MonitoringStatus.STARTING)

        try:
            # Loading the model can take seconds (PyTorch import, first-run
            # weight download), so it happens here in the monitoring
            # thread rather than in the user interface.
            self.person_detector.load()

            if self._stop_event.is_set():
                return

            self.camera.open()

            if self._stop_event.is_set():
                return

            with self._state_lock:
                self._started_at = time.time()
                self._updated_at = self._started_at
                self._last_error = None

            self._set_status(MonitoringStatus.RUNNING)

            logger.info("Privacy Guard monitoring started.")

            failed_reads = 0
            allowed_failures = self.settings.camera.reconnect_attempts

            while not self._stop_event.is_set():
                try:
                    frame = self.camera.read()

                except CameraError as exc:
                    if self._stop_event.is_set():
                        break

                    # Count failures in a row, not reconnects: a camera
                    # that reopens but never delivers images must still
                    # end in an error the user can see.
                    failed_reads += 1
                    logger.warning(
                        "Camera read failed (%s of %s): %s",
                        failed_reads,
                        allowed_failures + 1,
                        exc,
                    )

                    if failed_reads <= allowed_failures:
                        self._reconnect_camera(attempt=failed_reads)
                        continue

                    raise CameraError(
                        "The camera stopped sending images and could "
                        f"not be reopened: {exc}"
                    ) from exc

                failed_reads = 0
                self._record_captured_frame()

                if not self._should_process_frame(frame):
                    continue

                self._process_frame(frame)

        except (
            CameraError,
            PersonDetectorError,
            MonitoringServiceError,
        ) as exc:
            self._handle_error(exc)

        except Exception as exc:
            logger.exception(
                "Unexpected monitoring service failure."
            )
            self._handle_error(exc)

        finally:
            self.camera.stop()
            self.camera.release()

            if self._status != MonitoringStatus.ERROR:
                self._set_status(MonitoringStatus.STOPPED)

            logger.info("Privacy Guard monitoring stopped.")

    def _reconnect_camera(self, attempt: int) -> bool:
        """
        Close and reopen the camera after a failed read.

        Webcams drop out when another application grabs them or the
        computer wakes from sleep. Each attempt waits a little longer,
        and a stop request ends the wait immediately.
        """
        self.camera.release()

        if self._stop_event.wait(timeout=min(attempt, 3)):
            return False

        try:
            self.camera.open()

        except CameraError as exc:
            logger.warning(
                "Camera reconnect attempt %s failed: %s",
                attempt,
                exc,
            )
            return False

        logger.info("Camera reopened on attempt %s.", attempt)
        return True

    def _process_frame(self, frame: CameraFrame) -> None:
        detection = self.person_detector.detect(frame)
        tracking = self.person_tracker.update(detection)

        intrusion = self.intrusion_detector.evaluate(
            tracking_result=tracking,
            frame_width=frame.width,
            frame_height=frame.height,
        )

        privacy_action = self.privacy_controller.handle(
            intrusion
        )

        with self._state_lock:
            self._processed_frames += 1
            self._updated_at = time.time()

            self._latest_detection = detection
            self._latest_tracking = tracking
            self._latest_intrusion = intrusion
            self._latest_privacy_action = privacy_action

            if privacy_action.executed:
                self._privacy_actions += 1

        if (
            privacy_action.executed
            and self.settings.privacy.save_snapshot
        ):
            self._save_snapshot(frame)

        self._notify_frame_callback(
            frame=frame,
            detection=detection,
            tracking=tracking,
            intrusion=intrusion,
        )

        self._notify_state_callback()

    def _should_process_frame(
        self,
        frame: CameraFrame,
    ) -> bool:
        interval = max(
            1,
            self.settings.detection.inference_interval,
        )

        return (
            frame.frame_number == 1
            or frame.frame_number % interval == 0
        )

    def stop(
        self,
        wait: bool = True,
        timeout: float = 5.0,
    ) -> None:
        """
        Request monitoring to stop.

        Args:
            wait:
                Wait for the background thread to finish.
            timeout:
                Maximum number of seconds to wait.
        """
        with self._lifecycle_lock:
            if not self.is_running:
                return

            self._set_status(MonitoringStatus.STOPPING)
            self._stop_event.set()
            self.camera.stop()

            thread = self._thread

        if (
            wait
            and thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

            if thread.is_alive():
                logger.warning(
                    "Monitoring thread did not stop within %.1f seconds.",
                    timeout,
                )

    def restart(self) -> None:
        self.stop(wait=True)
        self.reset()
        self.start()

    def reset(self) -> None:
        if self.is_running:
            raise MonitoringServiceError(
                "Stop monitoring before resetting the service."
            )

        self.person_tracker.reset()
        self.intrusion_detector.reset()
        self.privacy_controller.reset()

        with self._state_lock:
            self._status = MonitoringStatus.STOPPED
            self._started_at = None
            self._updated_at = None

            self._captured_frames = 0
            self._processed_frames = 0
            self._privacy_actions = 0

            self._latest_detection = None
            self._latest_tracking = None
            self._latest_intrusion = None
            self._latest_privacy_action = None

            self._last_error = None

        self._stop_event.clear()
        logger.info("Monitoring service reset.")

    def get_snapshot(self) -> MonitoringSnapshot:
        """
        Return a thread-safe immutable view of current monitoring state.
        """
        with self._state_lock:
            return MonitoringSnapshot(
                status=self._status,
                started_at=self._started_at,
                updated_at=self._updated_at,
                captured_frames=self._captured_frames,
                processed_frames=self._processed_frames,
                privacy_actions=self._privacy_actions,
                latest_detection=self._latest_detection,
                latest_tracking=self._latest_tracking,
                latest_intrusion=self._latest_intrusion,
                latest_privacy_action=self._latest_privacy_action,
                last_error=self._last_error,
            )

    def _prepare_for_start(self) -> None:
        self._stop_event.clear()

        with self._state_lock:
            self._last_error = None

    def _record_captured_frame(self) -> None:
        with self._state_lock:
            self._captured_frames += 1
            self._updated_at = time.time()

    def _set_status(
        self,
        status: MonitoringStatus,
    ) -> None:
        with self._state_lock:
            self._status = status
            self._updated_at = time.time()

        self._notify_state_callback()

    def _handle_error(self, error: Exception) -> None:
        message = str(error)

        with self._state_lock:
            self._status = MonitoringStatus.ERROR
            self._updated_at = time.time()
            self._last_error = message

        logger.error(
            "Monitoring service entered error state: %s",
            message,
        )

        self._notify_state_callback()

    def _save_snapshot(self, frame: CameraFrame) -> None:
        try:
            self.snapshot_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            timestamp = time.strftime(
                "%Y%m%d_%H%M%S",
                time.localtime(frame.timestamp),
            )

            milliseconds = int(
                (frame.timestamp % 1) * 1000
            )

            filename = (
                f"intrusion_{timestamp}_{milliseconds:03d}.jpg"
            )

            output_path = self.snapshot_directory / filename

            success = cv2.imwrite(
                str(output_path),
                frame.image,
            )

            if not success:
                raise OSError(
                    "OpenCV could not write the snapshot."
                )

            logger.info(
                "Intrusion snapshot saved: %s",
                output_path,
            )

        except Exception:
            # Snapshot failure must never prevent the desktop action.
            logger.warning(
                "Could not save the intrusion snapshot.",
                exc_info=True,
            )

    def _notify_state_callback(self) -> None:
        if self.state_callback is None:
            return

        try:
            self.state_callback(self.get_snapshot())
        except Exception:
            logger.warning(
                "State callback raised an exception.",
                exc_info=True,
            )

    def _notify_frame_callback(
        self,
        frame: CameraFrame,
        detection: DetectionResult,
        tracking: TrackingResult,
        intrusion: IntrusionResult,
    ) -> None:
        if self.frame_callback is None:
            return

        try:
            self.frame_callback(
                frame,
                detection,
                tracking,
                intrusion,
            )
        except Exception:
            logger.warning(
                "Frame callback raised an exception.",
                exc_info=True,
            )
