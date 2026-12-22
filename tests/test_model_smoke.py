"""
End-to-end check with the real YOLO model.

Skipped unless Ultralytics is installed. The first run downloads the
official yolo11n.pt weights (about 6 MB) into a temporary folder, and
uses a photo of two people that ships with Ultralytics.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ultralytics = pytest.importorskip("ultralytics")

import cv2  # noqa: E402

from privacy_guard.configuration import Settings  # noqa: E402
from privacy_guard.detection import (  # noqa: E402
    IntrusionDetector,
    IntrusionStatus,
    PersonDetector,
    PersonTracker,
)

TWO_PEOPLE_PHOTO = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    data_directory = tmp_path_factory.mktemp("model-data")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PRIVACY_GUARD_DATA_DIR", str(data_directory))
        patch.setenv("YOLO_CONFIG_DIR", str(data_directory / "ultralytics"))

        detector = PersonDetector(Settings().detection)
        detector.load()

        assert (data_directory / "models" / "yolo11n.pt").is_file()

        yield detector


def test_usage_analytics_are_switched_off(detector):
    from ultralytics.utils import events

    assert events.events.enabled is False


def test_real_model_finds_both_people(detector):
    photo = cv2.imread(str(TWO_PEOPLE_PHOTO))

    result = detector.detect(photo)

    assert result.person_count == 2
    assert all(d.confidence >= 0.5 for d in result.detections)


def test_real_pipeline_triggers_on_the_second_person(detector):
    photo = cv2.imread(str(TWO_PEOPLE_PHOTO))
    settings = Settings()
    tracker = PersonTracker(settings.tracking)
    intrusion = IntrusionDetector(settings.intrusion)

    base = detector.detect(photo)
    statuses = []

    # Replay the same photo as a 10 fps camera stream.
    for step in range(12):
        frame_result = type(base)(
            detections=base.detections,
            frame_number=step + 1,
            timestamp=step * 0.1,
            inference_time_ms=base.inference_time_ms,
            frame_width=base.frame_width,
            frame_height=base.frame_height,
        )
        tracking = tracker.update(frame_result)
        decision = intrusion.evaluate(
            tracking_result=tracking,
            frame_width=base.frame_width,
            frame_height=base.frame_height,
        )
        statuses.append(decision.status)

    assert IntrusionStatus.TRIGGERED in statuses
    assert statuses[0] == IntrusionStatus.NO_PRIMARY_USER
