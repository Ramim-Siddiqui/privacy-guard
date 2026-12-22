"""Shared builders and fakes for the tests."""

from __future__ import annotations

from privacy_guard.detection import (
    BoundingBox,
    DetectionResult,
    PersonDetection,
)
from privacy_guard.privacy import DesktopActionResult

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def person(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    confidence: float = 0.9,
) -> PersonDetection:
    return PersonDetection(
        box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        confidence=confidence,
        class_id=0,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
    )


def detections(
    *people: PersonDetection,
    timestamp: float,
    frame_number: int | None = None,
) -> DetectionResult:
    return DetectionResult(
        detections=tuple(people),
        frame_number=frame_number,
        timestamp=timestamp,
        inference_time_ms=1.0,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
    )


# A large person in the middle of the frame: the computer user.
def user() -> PersonDetection:
    return person(200, 100, 440, 480)


# A smaller person at the side, further back: someone looking on.
def onlooker() -> PersonDetection:
    return person(500, 120, 600, 330)


class FakeDesktop:
    """Records calls instead of minimizing the real windows."""

    def __init__(self, succeed: bool = True, error: Exception | None = None):
        self.calls = 0
        self.succeed = succeed
        self.error = error
        self.resets = 0

    def show_desktop(self) -> DesktopActionResult:
        self.calls += 1

        if self.error is not None:
            raise self.error

        return DesktopActionResult(
            success=self.succeed,
            action="show_desktop",
            timestamp=0.0,
            message="ok" if self.succeed else "rate limited",
        )

    def reset_rate_limit(self) -> None:
        self.resets += 1
