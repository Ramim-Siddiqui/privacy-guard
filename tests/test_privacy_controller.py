from __future__ import annotations

import pytest
from helpers import FakeDesktop

from privacy_guard.configuration import PrivacySettings
from privacy_guard.detection import (
    IntrusionEvent,
    IntrusionResult,
    IntrusionStatus,
)
from privacy_guard.privacy import (
    PrivacyActionStatus,
    PrivacyController,
    WindowsDesktopError,
)
from privacy_guard.privacy import privacy_controller as controller_module


@pytest.fixture
def on_windows(monkeypatch):
    monkeypatch.setattr(controller_module.platform, "system", lambda: "Windows")


def event(track_id: int = 2, triggered_at: float = 10.0) -> IntrusionEvent:
    return IntrusionEvent(
        track_id=track_id,
        triggered_at=triggered_at,
        visible_duration=0.6,
        consecutive_frames=4,
        confidence=0.9,
        maximum_area_ratio=0.1,
        reason="test",
    )


def triggered(intrusion_event: IntrusionEvent | None) -> IntrusionResult:
    return IntrusionResult(
        status=IntrusionStatus.TRIGGERED,
        should_trigger=True,
        timestamp=10.0,
        event=intrusion_event,
        candidate_track_ids=(),
        cooldown_remaining=5.0,
        message="test",
    )


def clear() -> IntrusionResult:
    return IntrusionResult(
        status=IntrusionStatus.CLEAR,
        should_trigger=False,
        timestamp=10.0,
        event=None,
        candidate_track_ids=(),
        cooldown_remaining=0.0,
        message="clear",
    )


def test_no_action_without_a_trigger(on_windows):
    desktop = FakeDesktop()
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    result = controller.handle(clear())

    assert result.status == PrivacyActionStatus.IDLE
    assert desktop.calls == 0


def test_trigger_shows_the_desktop_once(on_windows):
    desktop = FakeDesktop()
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    result = controller.handle(triggered(event()))

    assert result.status == PrivacyActionStatus.EXECUTED
    assert result.succeeded
    assert desktop.calls == 1
    assert controller.last_action_result == result


def test_the_same_event_is_only_handled_once(on_windows):
    desktop = FakeDesktop()
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    controller.handle(triggered(event()))
    repeat = controller.handle(triggered(event()))
    new_event = controller.handle(triggered(event(triggered_at=20.0)))

    assert repeat.status == PrivacyActionStatus.DUPLICATE
    assert new_event.status == PrivacyActionStatus.EXECUTED
    assert desktop.calls == 2


def test_windows_failure_becomes_a_failed_result(on_windows):
    desktop = FakeDesktop(error=WindowsDesktopError("COM failed"))
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    result = controller.handle(triggered(event()))

    assert result.status == PrivacyActionStatus.FAILED
    assert result.failed
    assert result.error == "COM failed"


def test_rate_limited_desktop_is_not_counted_as_executed(on_windows):
    controller = PrivacyController(
        PrivacySettings(),
        desktop=FakeDesktop(succeed=False),
    )

    result = controller.handle(triggered(event()))

    assert result.status == PrivacyActionStatus.DUPLICATE
    assert not result.executed


def test_trigger_without_event_fails_safely(on_windows):
    desktop = FakeDesktop()
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    result = controller.handle(triggered(None))

    assert result.status == PrivacyActionStatus.FAILED
    assert desktop.calls == 0


def test_other_operating_systems_are_reported_as_unsupported(monkeypatch):
    monkeypatch.setattr(controller_module.platform, "system", lambda: "Linux")
    desktop = FakeDesktop()
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    result = controller.handle(triggered(event()))

    assert result.status == PrivacyActionStatus.UNSUPPORTED
    assert desktop.calls == 0


def test_sound_plays_only_when_enabled(on_windows, monkeypatch):
    sounds = []
    monkeypatch.setattr(
        PrivacyController,
        "_play_notification_sound",
        staticmethod(lambda: sounds.append("beep")),
    )

    quiet = PrivacyController(PrivacySettings(), desktop=FakeDesktop())
    loud = PrivacyController(
        PrivacySettings(play_sound=True),
        desktop=FakeDesktop(),
    )

    quiet.handle(triggered(event()))
    loud.handle(triggered(event()))

    assert sounds == ["beep"]


def test_unknown_action_is_rejected():
    with pytest.raises(ValueError, match="Unsupported privacy action"):
        PrivacyController(
            PrivacySettings(action="lock_screen"),
            desktop=FakeDesktop(),
        )


def test_reset_allows_the_same_event_again(on_windows):
    desktop = FakeDesktop()
    controller = PrivacyController(PrivacySettings(), desktop=desktop)

    controller.handle(triggered(event()))
    controller.reset()
    again = controller.handle(triggered(event()))

    assert again.status == PrivacyActionStatus.EXECUTED
    assert desktop.resets == 1
