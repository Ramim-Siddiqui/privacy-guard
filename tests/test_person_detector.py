from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from privacy_guard.camera import CameraFrame
from privacy_guard.configuration import DetectionSettings
from privacy_guard.detection import PersonDetector, PersonDetectorError
from privacy_guard.utils import get_bundle_directory, get_models_directory

resolve = PersonDetector._resolve_model_source


class FakeTensor:
    def __init__(self, values) -> None:
        self._values = np.asarray(values)

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class FakeBoxes:
    def __init__(self, rows) -> None:
        rows = np.asarray(rows, dtype=float).reshape(-1, 6)
        self.xyxy = FakeTensor(rows[:, :4])
        self.conf = FakeTensor(rows[:, 4])
        self.cls = FakeTensor(rows[:, 5])

    def __len__(self) -> int:
        return len(self.xyxy.numpy())


class FakeModel:
    """Stands in for an Ultralytics YOLO model."""

    def __init__(self, rows) -> None:
        self.rows = rows
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=FakeBoxes(self.rows))]


def image(width: int = 640, height: int = 480) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def detector_with(rows) -> tuple[PersonDetector, FakeModel]:
    detector = PersonDetector(DetectionSettings(confidence=0.4))
    model = FakeModel(rows)
    detector._model = model
    return detector, model


def test_creating_a_detector_does_not_load_the_model():
    detector = PersonDetector(DetectionSettings())

    assert not detector.is_loaded


def test_plain_model_name_resolves_to_the_user_model_folder():
    resolved = resolve("yolo11n.pt")

    # Ultralytics downloads official weights to exactly this path, so
    # the download never lands in the current working directory.
    assert resolved == str(get_models_directory() / "yolo11n.pt")
    assert get_models_directory().is_dir()


def test_absolute_model_path_must_exist(tmp_path):
    weights = tmp_path / "custom.pt"

    with pytest.raises(PersonDetectorError, match="not found"):
        resolve(str(weights))

    weights.write_bytes(b"weights")

    assert resolve(str(weights)) == str(weights.resolve())


def test_relative_model_path_is_resolved_from_the_project():
    with pytest.raises(PersonDetectorError) as error:
        resolve("models/missing.pt")

    assert str(get_bundle_directory() / "models" / "missing.pt") in str(
        error.value
    )


def test_empty_model_name_is_rejected():
    with pytest.raises(PersonDetectorError):
        resolve("   ")


def test_detect_returns_people_largest_first():
    detector, model = detector_with(
        [
            [500, 100, 600, 300, 0.8, 0],
            [200, 50, 450, 480, 0.95, 0],
        ]
    )
    frame = CameraFrame(image=image(), frame_number=7, timestamp=123.0)

    result = detector.detect(frame)

    assert result.person_count == 2
    assert result.frame_number == 7
    assert result.timestamp == 123.0
    assert [d.box.x1 for d in result.detections] == [200, 500]
    assert model.calls[0]["conf"] == 0.4
    assert model.calls[0]["classes"] == [0]


def test_other_classes_and_empty_boxes_are_dropped():
    detector, _ = detector_with(
        [
            [10, 10, 100, 200, 0.9, 2],  # a car
            [50, 50, 50, 150, 0.9, 0],  # zero width
            [100, 100, 300, 400, 0.9, 0],
        ]
    )

    result = detector.detect(image())

    assert result.person_count == 1


def test_boxes_are_clamped_to_the_frame():
    detector, _ = detector_with([[-20, -5, 700, 500, 0.9, 0]])

    box = detector.detect(image()).detections[0].box

    assert (box.x1, box.y1, box.x2, box.y2) == (0, 0, 640, 480)


def test_no_results_means_no_people():
    detector, _ = detector_with(np.empty((0, 6)))

    assert detector.detect(image()).person_count == 0


@pytest.mark.parametrize(
    "bad_image",
    [
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 4), dtype=np.uint8),
    ],
)
def test_invalid_images_are_rejected(bad_image):
    detector, _ = detector_with([])

    with pytest.raises(PersonDetectorError):
        detector.detect(bad_image)


def test_model_errors_are_wrapped():
    detector, model = detector_with([])

    def broken_predict(**kwargs):
        raise RuntimeError("CUDA exploded")

    model.predict = broken_predict

    with pytest.raises(PersonDetectorError, match="CUDA exploded"):
        detector.detect(image())
