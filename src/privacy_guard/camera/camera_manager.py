from __future__ import annotations

import logging
import platform
import threading
import time
from dataclasses import dataclass
from typing import Generator

import cv2
import numpy as np

from privacy_guard.configuration.settings import CameraSettings


logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


@dataclass(slots=True)
class CameraFrame:
    image: np.ndarray
    frame_number: int
    timestamp: float

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class CameraManager:
    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings

        self._capture: cv2.VideoCapture | None = None
        self._lock = threading.Lock()

        self._running = False
        self._frame_number = 0
        self._last_frame_time = 0.0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return bool(
                self._capture is not None
                and self._capture.isOpened()
            )

    @property
    def is_running(self) -> bool:
        return self._running

    def _get_backend(self) -> int:
        backend = self.settings.backend.lower()

        if backend == "dshow":
            return cv2.CAP_DSHOW

        if backend == "msmf":
            return cv2.CAP_MSMF

        if platform.system() == "Windows":
            return cv2.CAP_DSHOW

        return cv2.CAP_ANY

    def open(self) -> None:
        if self.is_open:
            return

        backend = self._get_backend()

        capture = cv2.VideoCapture(
            self.settings.device_index,
            backend,
        )

        if not capture.isOpened():
            capture.release()
            raise CameraError(
                "Unable to open camera "
                f"with device index {self.settings.device_index}."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        capture.set(cv2.CAP_PROP_FPS, self.settings.target_fps)

        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._lock:
            self._capture = capture
            self._frame_number = 0
            self._last_frame_time = 0.0

        self._warm_up()
        logger.info("Camera opened successfully.")

    def _warm_up(self) -> None:
        for _ in range(self.settings.warmup_frames):
            with self._lock:
                capture = self._capture

                if capture is None:
                    return

                capture.read()

            time.sleep(0.02)

    def read(self) -> CameraFrame:
        if not self.is_open:
            raise CameraError("Camera is not open.")

        minimum_interval = 1.0 / self.settings.target_fps
        elapsed = time.monotonic() - self._last_frame_time

        if elapsed < minimum_interval:
            time.sleep(minimum_interval - elapsed)

        with self._lock:
            capture = self._capture

            if capture is None:
                raise CameraError("Camera was unexpectedly released.")

            success, image = capture.read()

        if not success or image is None or image.size == 0:
            raise CameraError("Failed to read a frame from the camera.")

        self._frame_number += 1
        self._last_frame_time = time.monotonic()

        return CameraFrame(
            image=image,
            frame_number=self._frame_number,
            timestamp=time.time(),
        )

    def reconnect(self) -> bool:
        logger.warning("Attempting to reconnect to the camera.")

        self.release()

        for attempt in range(
            1,
            self.settings.reconnect_attempts + 1,
        ):
            try:
                self.open()
                logger.info(
                    "Camera reconnected on attempt %s.",
                    attempt,
                )
                return True
            except CameraError as exc:
                logger.warning(
                    "Camera reconnect attempt %s failed: %s",
                    attempt,
                    exc,
                )
                time.sleep(min(attempt, 3))

        return False

    def frames(self) -> Generator[CameraFrame, None, None]:
        if not self.is_open:
            self.open()

        self._running = True

        try:
            while self._running:
                try:
                    yield self.read()
                except CameraError:
                    if not self.reconnect():
                        raise
        finally:
            self._running = False
            self.release()

    def stop(self) -> None:
        self._running = False

    def release(self) -> None:
        with self._lock:
            capture = self._capture
            self._capture = None

        if capture is not None:
            capture.release()

        logger.info("Camera released.")

    def __enter__(self) -> CameraManager:
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()