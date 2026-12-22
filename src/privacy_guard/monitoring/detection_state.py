from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from privacy_guard.detection import (
    DetectionResult,
    IntrusionResult,
    TrackingResult,
)
from privacy_guard.privacy import PrivacyActionResult


class MonitoringStatus(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(slots=True, frozen=True)
class MonitoringSnapshot:
    status: MonitoringStatus
    started_at: float | None
    updated_at: float | None

    captured_frames: int
    processed_frames: int
    privacy_actions: int

    latest_detection: DetectionResult | None
    latest_tracking: TrackingResult | None
    latest_intrusion: IntrusionResult | None
    latest_privacy_action: PrivacyActionResult | None

    last_error: str | None

    @property
    def is_running(self) -> bool:
        return self.status == MonitoringStatus.RUNNING

    @property
    def visible_person_count(self) -> int:
        if self.latest_tracking is None:
            return 0

        return self.latest_tracking.visible_person_count

    @property
    def primary_track_id(self) -> int | None:
        if self.latest_tracking is None:
            return None

        return self.latest_tracking.primary_track_id
