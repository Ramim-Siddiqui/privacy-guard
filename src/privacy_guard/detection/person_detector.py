from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from privacy_guard.camera.camera_manager import CameraFrame
from privacy_guard.configuration.settings import DetectionSettings

if TYPE_CHECKING:
    from ultralytics import YOLO

from privacy_guard.utils.paths import (
    get_bundle_directory,
    get_model_path,
)

logger = logging.getLogger(__name__)


def _disable_ultralytics_analytics() -> None:
    """
    Stop Ultralytics from sending anonymous usage analytics.

    By default Ultralytics reports each prediction run (library versions,
    CPU, model name) to Google Analytics. A privacy tool should not talk
    to the internet while it watches the camera, so analytics are turned
    off for this process only. The user's global Ultralytics settings
    are left unchanged.
    """
    try:
        from ultralytics.utils import events

        events.events.enabled = False

    except Exception:
        # A future Ultralytics release may move this. Detection must
        # still work, so only log it.
        logger.warning(
            "Could not switch off Ultralytics usage analytics.",
            exc_info=True,
        )


class PersonDetectorError(RuntimeError):
    """Raised when the person detector cannot load or run."""


@dataclass(slots=True, frozen=True)
class BoundingBox:
    """
    Bounding-box coordinates in pixel space.

    Coordinates use the YOLO xyxy format:
    top-left (x1, y1) and bottom-right (x2, y2).
    """

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center_x(self) -> int:
        return self.x1 + self.width // 2

    @property
    def center_y(self) -> int:
        return self.y1 + self.height // 2

    @property
    def center(self) -> tuple[int, int]:
        return self.center_x, self.center_y

    def area_ratio(
        self,
        frame_width: int,
        frame_height: int,
    ) -> float:
        frame_area = frame_width * frame_height

        if frame_area <= 0:
            return 0.0

        return self.area / frame_area

    def normalized(
        self,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float, float, float]:
        if frame_width <= 0 or frame_height <= 0:
            return 0.0, 0.0, 0.0, 0.0

        return (
            self.x1 / frame_width,
            self.y1 / frame_height,
            self.x2 / frame_width,
            self.y2 / frame_height,
        )


@dataclass(slots=True, frozen=True)
class PersonDetection:
    box: BoundingBox
    confidence: float
    class_id: int
    frame_width: int
    frame_height: int

    @property
    def area_ratio(self) -> float:
        return self.box.area_ratio(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
        )

    @property
    def center(self) -> tuple[int, int]:
        return self.box.center

    @property
    def normalized_box(
        self,
    ) -> tuple[float, float, float, float]:
        return self.box.normalized(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
        )


@dataclass(slots=True, frozen=True)
class DetectionResult:
    detections: tuple[PersonDetection, ...]
    frame_number: int | None
    timestamp: float
    inference_time_ms: float
    frame_width: int
    frame_height: int

    @property
    def person_count(self) -> int:
        return len(self.detections)

    @property
    def has_person(self) -> bool:
        return self.person_count > 0

    @property
    def has_multiple_people(self) -> bool:
        return self.person_count > 1


class PersonDetector:
    """
    Detect people in camera frames using an Ultralytics YOLO model.

    The model is loaded on first use, or explicitly with `load()`, so
    that creating a detector never blocks the user interface. Only
    detections matching `person_class_id` are returned.
    """

    def __init__(self, settings: DetectionSettings) -> None:
        self.settings = settings

        self._model: YOLO | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """
        Load the YOLO model if it is not loaded yet.

        The first run downloads official weights such as yolo11n.pt into
        the user's model folder, so this can take a few seconds.
        """
        with self._lock:
            if self._model is None:
                self._model = self._load_model()

    def _load_model(self) -> YOLO:
        model_source = self._resolve_model_source(
            self.settings.model
        )

        try:
            logger.info(
                "Loading YOLO model: %s",
                model_source,
            )

            # Imported here because Ultralytics pulls in PyTorch, which
            # takes seconds to import.
            from ultralytics import YOLO

            _disable_ultralytics_analytics()

            model = YOLO(model_source)

            logger.info(
                "YOLO model loaded successfully: %s",
                model_source,
            )

            return model

        except Exception as exc:
            raise PersonDetectorError(
                f"Could not load YOLO model "
                f"'{model_source}': {exc}"
            ) from exc

    @staticmethod
    def _resolve_model_source(
        configured_model: str,
    ) -> str:
        """
        Resolve a configured YOLO model.

        Resolution behavior:

        - Absolute paths are used directly.
        - Relative paths containing directories are resolved from the
          project or PyInstaller bundle directory.
        - Simple filenames are looked up in the writable user model
          directory. If the file is not there yet, its full path in that
          directory is passed to Ultralytics, which downloads official
          weights such as yolo11n.pt to exactly that path. Passing the
          bare name would download into the current working directory,
          which is C:\\Windows\\System32 when Windows starts the app.
        """
        model_value = configured_model.strip()

        if not model_value:
            raise PersonDetectorError(
                "No YOLO model was specified in the configuration."
            )

        configured_path = Path(model_value).expanduser()

        if configured_path.is_absolute():
            resolved_path = configured_path.resolve()

            if not resolved_path.is_file():
                raise PersonDetectorError(
                    f"YOLO model file was not found: "
                    f"{resolved_path}"
                )

            return str(resolved_path)

        # A path such as assets/models/custom.pt is relative to the
        # project root or bundled executable resources.
        if configured_path.parent != Path("."):
            bundled_path = (
                get_bundle_directory()
                / configured_path
            ).resolve()

            if not bundled_path.is_file():
                raise PersonDetectorError(
                    f"YOLO model file was not found: "
                    f"{bundled_path}"
                )

            return str(bundled_path)

        # A simple name such as yolo11n.pt lives in the application's
        # writable model directory.
        user_model_path = get_model_path(
            configured_path.name
        )

        if not user_model_path.is_file():
            user_model_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        return str(user_model_path)

    def detect(
        self,
        frame: CameraFrame | np.ndarray,
    ) -> DetectionResult:
        """
        Detect people in one frame.

        Args:
            frame:
                A CameraFrame returned by CameraManager or a BGR NumPy
                image returned by OpenCV.

        Returns:
            DetectionResult containing all detected people.
        """
        image, frame_number, timestamp = self._extract_frame_data(frame)
        self._validate_image(image)

        frame_height, frame_width = image.shape[:2]

        self.load()

        if self._model is None:
            raise PersonDetectorError("YOLO model is not loaded.")

        started_at = time.perf_counter()

        try:
            # The lock prevents simultaneous inference calls from the
            # Streamlit preview and background monitoring threads.
            with self._lock:
                results = self._model.predict(
                    source=image,
                    conf=self.settings.confidence,
                    classes=[self.settings.person_class_id],
                    verbose=False,
                )
        except Exception as exc:
            raise PersonDetectorError(
                f"Person detection failed: {exc}"
            ) from exc

        inference_time_ms = (
            time.perf_counter() - started_at
        ) * 1000.0

        detections = self._parse_results(
            results=results,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        # Largest detections come first. This will help us select the
        # primary user during the tracking stage.
        detections.sort(
            key=lambda detection: detection.box.area,
            reverse=True,
        )

        return DetectionResult(
            detections=tuple(detections),
            frame_number=frame_number,
            timestamp=timestamp,
            inference_time_ms=inference_time_ms,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    def _extract_frame_data(
        self,
        frame: CameraFrame | np.ndarray,
    ) -> tuple[np.ndarray, int | None, float]:
        if isinstance(frame, CameraFrame):
            return (
                frame.image,
                frame.frame_number,
                frame.timestamp,
            )

        if isinstance(frame, np.ndarray):
            return frame, None, time.time()

        raise TypeError(
            "frame must be a CameraFrame or NumPy array."
        )

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if image is None:
            raise PersonDetectorError("The provided frame is None.")

        if not isinstance(image, np.ndarray):
            raise PersonDetectorError(
                "The provided frame is not a NumPy array."
            )

        if image.size == 0:
            raise PersonDetectorError("The provided frame is empty.")

        if image.ndim != 3:
            raise PersonDetectorError(
                "The frame must be a three-dimensional BGR image."
            )

        if image.shape[2] != 3:
            raise PersonDetectorError(
                "The frame must contain exactly three color channels."
            )

    def _parse_results(
        self,
        results: Sequence,
        frame_width: int,
        frame_height: int,
    ) -> list[PersonDetection]:
        detections: list[PersonDetection] = []

        if not results:
            return detections

        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return detections

        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        for coordinates_row, confidence, class_id in zip(
            coordinates,
            confidences,
            class_ids,
            strict=True,
        ):
            if class_id != self.settings.person_class_id:
                continue

            x1, y1, x2, y2 = coordinates_row

            bounding_box = BoundingBox(
                x1=max(0, min(int(round(x1)), frame_width - 1)),
                y1=max(0, min(int(round(y1)), frame_height - 1)),
                x2=max(0, min(int(round(x2)), frame_width)),
                y2=max(0, min(int(round(y2)), frame_height)),
            )

            if bounding_box.width <= 0 or bounding_box.height <= 0:
                continue

            detections.append(
                PersonDetection(
                    box=bounding_box,
                    confidence=float(confidence),
                    class_id=int(class_id),
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )

        return detections

    def annotate(
        self,
        frame: CameraFrame | np.ndarray,
        result: DetectionResult,
    ) -> np.ndarray:
        """
        Return a copy of the frame with detection boxes and labels.

        This method is intended for the Streamlit test interface.
        """
        image = (
            frame.image
            if isinstance(frame, CameraFrame)
            else frame
        )

        self._validate_image(image)
        annotated = image.copy()

        for index, detection in enumerate(
            result.detections,
            start=1,
        ):
            box = detection.box

            color = (0, 200, 0)

            cv2.rectangle(
                annotated,
                (box.x1, box.y1),
                (box.x2, box.y2),
                color,
                2,
            )

            label = (
                f"Person {index} "
                f"{detection.confidence:.0%} "
                f"area={detection.area_ratio:.1%}"
            )

            self._draw_label(
                image=annotated,
                text=label,
                x=box.x1,
                y=box.y1,
                color=color,
            )

        status_text = (
            f"People: {result.person_count} | "
            f"Inference: {result.inference_time_ms:.1f} ms"
        )

        cv2.putText(
            annotated,
            status_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return annotated

    @staticmethod
    def _draw_label(
        image: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness,
        )

        label_top = max(0, y - text_height - baseline - 8)
        label_bottom = label_top + text_height + baseline + 8
        label_right = min(image.shape[1], x + text_width + 8)

        cv2.rectangle(
            image,
            (x, label_top),
            (label_right, label_bottom),
            color,
            -1,
        )

        cv2.putText(
            image,
            text,
            (x + 4, label_bottom - baseline - 4),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
