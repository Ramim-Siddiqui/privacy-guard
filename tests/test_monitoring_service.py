from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from helpers import FakeDesktop, detections, onlooker, user

from privacy_guard.camera import CameraError, CameraFrame
from privacy_guard.configuration import Settings
from privacy_guard.detection import PersonDetectorError
from privacy_guard.monitoring import MonitoringService, MonitoringStatus
from privacy_guard.privacy import PrivacyController
from privacy_guard.privacy import privacy_controller as controller_module

TIMEOUT = 10.0


class FakeCamera:
    """
    Produces blank frames. `fail_reads` lists frame numbers whose read
    fails once, and `failing_opens` makes that many open() calls fail.
    """

    def __init__(self, fail_reads=(), failing_opens=0, always_fail=False):
        self.fail_reads = set(fail_reads)
        self.failing_opens = failing_opens
        self.always_fail = always_fail
        self.opens = 0
        self.releases = 0
        self.reads = 0
        self._open = False

    def open(self) -> None:
        self.opens += 1

        if self.failing_opens > 0:
            self.failing_opens -= 1
            raise CameraError("camera busy")

        self._open = True

    def read(self) -> CameraFrame:
        time.sleep(0.002)
        self.reads += 1

        if self.always_fail or self.reads in self.fail_reads:
            self.fail_reads.discard(self.reads)
            raise CameraError("lost frame")

        return CameraFrame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            frame_number=self.reads,
            timestamp=time.time(),
        )

    def stop(self) -> None:
        pass

    def release(self) -> None:
        self.releases += 1
        self._open = False


class FakeDetector:
    """The user is always there; an onlooker appears from frame 10."""

    def __init__(self, load_error=None, load_gate=None):
        self.loads = 0
        self.load_error = load_error
        self.load_gate = load_gate

    def load(self) -> None:
        self.loads += 1

        if self.load_gate is not None:
            self.load_gate.wait(TIMEOUT)

        if self.load_error is not None:
            raise self.load_error

    def detect(self, frame: CameraFrame):
        people = [user()]

        if frame.frame_number >= 10:
            people.append(onlooker())

        return detections(
            *people,
            timestamp=frame.timestamp,
            frame_number=frame.frame_number,
        )


@pytest.fixture
def settings() -> Settings:
    settings = Settings()
    settings.camera.reconnect_attempts = 1
    settings.detection.inference_interval = 1
    settings.tracking.primary_confirmation_frames = 2
    settings.intrusion.consecutive_frames = 2
    settings.intrusion.minimum_visible_seconds = 0.0
    settings.intrusion.cooldown_seconds = 60.0
    return settings


@pytest.fixture(autouse=True)
def on_windows(monkeypatch):
    monkeypatch.setattr(controller_module.platform, "system", lambda: "Windows")


def make_service(settings, camera=None, detector=None, desktop=None, **kwargs):
    desktop = desktop or FakeDesktop()

    service = MonitoringService(
        settings,
        camera=camera or FakeCamera(),
        person_detector=detector or FakeDetector(),
        privacy_controller=PrivacyController(settings.privacy, desktop=desktop),
        **kwargs,
    )
    return service, desktop


def wait_for(condition, timeout=TIMEOUT) -> bool:
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)

    return False


def test_onlooker_triggers_the_privacy_action(settings):
    service, desktop = make_service(settings)

    service.start()

    try:
        assert wait_for(lambda: service.get_snapshot().privacy_actions >= 1)
    finally:
        service.stop(wait=True)

    snapshot = service.get_snapshot()

    assert snapshot.status == MonitoringStatus.STOPPED
    assert desktop.calls == 1
    assert snapshot.primary_track_id == 1
    assert service.person_detector.loads == 1
    assert service.camera.releases >= 1


def test_a_dropped_frame_reconnects_instead_of_stopping(settings):
    camera = FakeCamera(fail_reads={3})
    service, _ = make_service(settings, camera=camera)

    service.start()

    try:
        assert wait_for(lambda: service.get_snapshot().processed_frames >= 8)
        assert service.get_snapshot().status == MonitoringStatus.RUNNING
    finally:
        service.stop(wait=True)

    assert camera.opens == 2


def test_a_camera_that_stays_broken_ends_in_an_error(settings):
    camera = FakeCamera(always_fail=True)
    service, _ = make_service(settings, camera=camera)

    service.start()

    assert wait_for(
        lambda: service.get_snapshot().status == MonitoringStatus.ERROR
    )

    snapshot = service.get_snapshot()

    assert "could not be reopened" in snapshot.last_error
    assert not service.is_running


def test_model_load_failure_is_reported_without_opening_the_camera(settings):
    camera = FakeCamera()
    detector = FakeDetector(
        load_error=PersonDetectorError("no internet for the first download")
    )
    service, _ = make_service(settings, camera=camera, detector=detector)

    service.start()

    assert wait_for(
        lambda: service.get_snapshot().status == MonitoringStatus.ERROR
    )
    assert "no internet" in service.get_snapshot().last_error
    assert camera.opens == 0


def test_stop_during_startup_does_not_open_the_camera(settings):
    gate = threading.Event()
    camera = FakeCamera()
    service, _ = make_service(
        settings,
        camera=camera,
        detector=FakeDetector(load_gate=gate),
    )

    service.start()
    assert wait_for(lambda: service.person_detector.loads == 1)

    service.stop(wait=False)
    gate.set()
    service.thread.join(TIMEOUT)

    assert service.get_snapshot().status == MonitoringStatus.STOPPED
    assert camera.opens == 0


def test_snapshot_is_saved_when_enabled(settings, tmp_path):
    settings.privacy.save_snapshot = True
    snapshots = tmp_path / "snapshots"
    service, _ = make_service(settings, snapshot_directory=snapshots)

    service.start()

    try:
        assert wait_for(lambda: any(snapshots.glob("intrusion_*.jpg")))
    finally:
        service.stop(wait=True)


def test_reset_requires_a_stopped_service(settings):
    gate = threading.Event()
    service, _ = make_service(
        settings,
        detector=FakeDetector(load_gate=gate),
    )

    service.start()

    try:
        with pytest.raises(Exception, match="Stop monitoring"):
            service.reset()
    finally:
        gate.set()
        service.stop(wait=True)

    service.reset()
    assert service.get_snapshot().captured_frames == 0
