from __future__ import annotations

from helpers import FRAME_HEIGHT, FRAME_WIDTH, detections, person, user

from privacy_guard.configuration import IntrusionSettings, TrackingSettings
from privacy_guard.detection import (
    IntrusionDetector,
    IntrusionStatus,
    PersonTracker,
)

STEP = 0.1


class Scene:
    """Feed scripted detections through the real tracker and detector."""

    def __init__(self, **intrusion_overrides) -> None:
        intrusion = dict(
            consecutive_frames=3,
            minimum_visible_seconds=0.2,
            cooldown_seconds=1.0,
        )
        intrusion.update(intrusion_overrides)

        self.tracker = PersonTracker(
            TrackingSettings(primary_confirmation_frames=2)
        )
        self.detector = IntrusionDetector(IntrusionSettings(**intrusion))
        self.time = 0.0

    def frame(self, *people):
        tracking = self.tracker.update(
            detections(*people, timestamp=self.time)
        )
        self.time += STEP

        return self.detector.evaluate(
            tracking_result=tracking,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
        )

    def settle(self):
        """Let the tracker confirm the user as the primary person."""
        self.frame(user())
        return self.frame(user())


def onlooker():
    return person(480, 100, 600, 330)


def tiny_person():
    # About 0.4% of the frame: far away or a false detection.
    return person(10, 10, 40, 50)


def test_nothing_happens_before_the_primary_user_is_known():
    scene = Scene()

    result = scene.frame(user(), onlooker())

    assert result.status == IntrusionStatus.NO_PRIMARY_USER
    assert not result.should_trigger


def test_user_alone_is_clear():
    scene = Scene()

    result = scene.settle()

    assert result.status == IntrusionStatus.CLEAR
    assert not result.should_trigger


def test_onlooker_triggers_after_consecutive_frames_and_minimum_time():
    scene = Scene()
    scene.settle()

    statuses = [scene.frame(user(), onlooker()) for _ in range(3)]

    assert [result.status for result in statuses] == [
        IntrusionStatus.OBSERVING,
        IntrusionStatus.OBSERVING,
        IntrusionStatus.TRIGGERED,
    ]

    triggered = statuses[-1]

    assert triggered.should_trigger
    assert triggered.event is not None
    assert triggered.event.track_id == 2
    assert triggered.event.consecutive_frames == 3


def test_minimum_visible_time_is_required_as_well_as_frames():
    scene = Scene(consecutive_frames=2, minimum_visible_seconds=0.25)
    scene.settle()

    results = [scene.frame(user(), onlooker()) for _ in range(4)]

    # Frames arrive 0.1 s apart: two frames are enough, but 0.25 s of
    # visibility is only reached on the fourth frame.
    assert [result.should_trigger for result in results] == [
        False,
        False,
        False,
        True,
    ]


def test_a_missed_frame_restarts_the_count():
    scene = Scene()
    scene.settle()

    scene.frame(user(), onlooker())
    scene.frame(user(), onlooker())
    gap = scene.frame(user())
    after_gap = [scene.frame(user(), onlooker()) for _ in range(2)]

    assert gap.status == IntrusionStatus.CLEAR
    assert not any(result.should_trigger for result in after_gap)


def test_tiny_detections_are_ignored():
    scene = Scene()
    scene.settle()

    results = [scene.frame(user(), tiny_person()) for _ in range(5)]

    assert all(result.status == IntrusionStatus.CLEAR for result in results)


def test_tiny_detections_count_when_the_filter_is_off():
    scene = Scene(ignore_small_detections=False)
    scene.settle()

    results = [scene.frame(user(), tiny_person()) for _ in range(3)]

    assert results[-1].should_trigger


def test_cooldown_then_the_person_must_be_seen_again():
    scene = Scene(cooldown_seconds=0.5)
    scene.settle()

    for _ in range(3):
        triggered = scene.frame(user(), onlooker())

    assert triggered.should_trigger

    during_cooldown = [scene.frame(user(), onlooker()) for _ in range(5)]

    assert all(
        result.status == IntrusionStatus.COOLDOWN
        for result in during_cooldown
    )
    assert not any(result.should_trigger for result in during_cooldown)

    after_cooldown = [scene.frame(user(), onlooker()) for _ in range(3)]

    assert [result.should_trigger for result in after_cooldown] == [
        False,
        False,
        True,
    ]


def test_reset_clears_the_cooldown():
    scene = Scene(cooldown_seconds=60.0)
    scene.settle()

    for _ in range(3):
        scene.frame(user(), onlooker())

    assert scene.frame(user(), onlooker()).status == IntrusionStatus.COOLDOWN

    scene.detector.reset()

    assert scene.frame(user(), onlooker()).status == IntrusionStatus.OBSERVING
