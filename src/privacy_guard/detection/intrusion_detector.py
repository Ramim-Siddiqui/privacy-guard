from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from privacy_guard.configuration.settings import IntrusionSettings
from privacy_guard.detection.person_tracker import (
    TrackedPerson,
    TrackingResult,
)


logger = logging.getLogger(__name__)


class IntrusionStatus(str, Enum):
    NO_PRIMARY_USER = "no_primary_user"
    CLEAR = "clear"
    OBSERVING = "observing"
    TRIGGERED = "triggered"
    COOLDOWN = "cooldown"


@dataclass(slots=True)
class IntrusionCandidate:
    track_id: int
    first_seen_at: float
    last_seen_at: float
    consecutive_frames: int
    maximum_area_ratio: float
    confidence: float

    @property
    def visible_duration(self) -> float:
        return max(0.0, self.last_seen_at - self.first_seen_at)

    def update(
        self,
        person: TrackedPerson,
        timestamp: float,
        frame_area: int,
    ) -> None:
        self.last_seen_at = timestamp
        self.consecutive_frames += 1
        self.confidence = person.confidence

        if frame_area > 0:
            area_ratio = person.box.area / frame_area
            self.maximum_area_ratio = max(
                self.maximum_area_ratio,
                area_ratio,
            )


@dataclass(slots=True, frozen=True)
class IntrusionEvent:
    track_id: int
    triggered_at: float
    visible_duration: float
    consecutive_frames: int
    confidence: float
    maximum_area_ratio: float
    reason: str


@dataclass(slots=True, frozen=True)
class IntrusionResult:
    status: IntrusionStatus
    should_trigger: bool
    timestamp: float

    event: IntrusionEvent | None
    candidate_track_ids: tuple[int, ...]

    cooldown_remaining: float
    message: str

    @property
    def is_clear(self) -> bool:
        return self.status == IntrusionStatus.CLEAR

    @property
    def is_observing(self) -> bool:
        return self.status == IntrusionStatus.OBSERVING

    @property
    def is_in_cooldown(self) -> bool:
        return self.status == IntrusionStatus.COOLDOWN


class IntrusionDetector:
    """
    Decide whether an additional person should activate privacy mode.

    A trigger is produced only when:

    1. The primary computer user is visible.
    2. Another person is visible.
    3. The other person is large enough to be considered meaningful.
    4. They remain visible for the required number of consecutive frames.
    5. They remain visible for the configured minimum duration.
    6. The detector is not currently in its cooldown period.
    """

    def __init__(self, settings: IntrusionSettings) -> None:
        self.settings = settings

        self._candidates: dict[int, IntrusionCandidate] = {}
        self._last_triggered_at: float | None = None
        self._last_triggered_track_id: int | None = None

    @property
    def candidate_count(self) -> int:
        return len(self._candidates)

    def evaluate(
        self,
        tracking_result: TrackingResult,
        frame_width: int,
        frame_height: int,
    ) -> IntrusionResult:
        timestamp = tracking_result.timestamp
        frame_area = max(0, frame_width * frame_height)

        cooldown_remaining = self._cooldown_remaining(timestamp)

        if cooldown_remaining > 0:
            self._synchronize_candidates(
                tracking_result=tracking_result,
                timestamp=timestamp,
                frame_area=frame_area,
            )

            return IntrusionResult(
                status=IntrusionStatus.COOLDOWN,
                should_trigger=False,
                timestamp=timestamp,
                event=None,
                candidate_track_ids=tuple(
                    sorted(self._candidates)
                ),
                cooldown_remaining=cooldown_remaining,
                message=(
                    "Privacy action is in cooldown for "
                    f"{cooldown_remaining:.1f} more seconds."
                ),
            )

        primary_user = tracking_result.primary_user

        # We never trigger unless the known computer user is currently
        # visible. This helps prevent false triggers when their track is lost.
        if primary_user is None or not primary_user.is_visible:
            self._candidates.clear()

            return IntrusionResult(
                status=IntrusionStatus.NO_PRIMARY_USER,
                should_trigger=False,
                timestamp=timestamp,
                event=None,
                candidate_track_ids=(),
                cooldown_remaining=0.0,
                message="Waiting for the primary user.",
            )

        eligible_people = self._eligible_other_people(
            tracking_result=tracking_result,
            frame_area=frame_area,
        )

        self._update_candidates(
            people=eligible_people,
            timestamp=timestamp,
            frame_area=frame_area,
        )

        confirmed_candidate = self._find_confirmed_candidate()

        if confirmed_candidate is not None:
            event = self._create_event(
                candidate=confirmed_candidate,
                timestamp=timestamp,
            )

            self._last_triggered_at = timestamp
            self._last_triggered_track_id = (
                confirmed_candidate.track_id
            )

            # Clear candidates so a person must be observed again after
            # the cooldown before another privacy trigger is produced.
            self._candidates.clear()

            logger.warning(
                "Privacy intrusion triggered by track %s.",
                event.track_id,
            )

            return IntrusionResult(
                status=IntrusionStatus.TRIGGERED,
                should_trigger=True,
                timestamp=timestamp,
                event=event,
                candidate_track_ids=(),
                cooldown_remaining=self.settings.cooldown_seconds,
                message=(
                    f"Additional person detected: track "
                    f"{event.track_id}."
                ),
            )

        if self._candidates:
            return IntrusionResult(
                status=IntrusionStatus.OBSERVING,
                should_trigger=False,
                timestamp=timestamp,
                event=None,
                candidate_track_ids=tuple(
                    sorted(self._candidates)
                ),
                cooldown_remaining=0.0,
                message=self._observation_message(),
            )

        return IntrusionResult(
            status=IntrusionStatus.CLEAR,
            should_trigger=False,
            timestamp=timestamp,
            event=None,
            candidate_track_ids=(),
            cooldown_remaining=0.0,
            message="No additional person detected.",
        )

    def _eligible_other_people(
        self,
        tracking_result: TrackingResult,
        frame_area: int,
    ) -> list[TrackedPerson]:
        eligible: list[TrackedPerson] = []

        for person in tracking_result.other_people:
            if not person.is_visible:
                continue

            if (
                self._last_triggered_track_id == person.track_id
                and self._cooldown_remaining(
                    tracking_result.timestamp
                ) > 0
            ):
                continue

            area_ratio = (
                person.box.area / frame_area
                if frame_area > 0
                else 0.0
            )

            if (
                self.settings.ignore_small_detections
                and area_ratio
                < self.settings.minimum_box_area_ratio
            ):
                continue

            eligible.append(person)

        return eligible

    def _update_candidates(
        self,
        people: list[TrackedPerson],
        timestamp: float,
        frame_area: int,
    ) -> None:
        visible_track_ids = {
            person.track_id for person in people
        }

        # Consecutive means the person must be eligible in every
        # evaluation. A missed evaluation resets their candidate.
        missing_candidate_ids = (
            set(self._candidates) - visible_track_ids
        )

        for track_id in missing_candidate_ids:
            del self._candidates[track_id]

        for person in people:
            candidate = self._candidates.get(person.track_id)

            if candidate is None:
                area_ratio = (
                    person.box.area / frame_area
                    if frame_area > 0
                    else 0.0
                )

                self._candidates[person.track_id] = (
                    IntrusionCandidate(
                        track_id=person.track_id,
                        first_seen_at=timestamp,
                        last_seen_at=timestamp,
                        consecutive_frames=1,
                        maximum_area_ratio=area_ratio,
                        confidence=person.confidence,
                    )
                )
                continue

            candidate.update(
                person=person,
                timestamp=timestamp,
                frame_area=frame_area,
            )

    def _synchronize_candidates(
        self,
        tracking_result: TrackingResult,
        timestamp: float,
        frame_area: int,
    ) -> None:
        """
        Track current people during cooldown without allowing a trigger.

        Keeping this state synchronized prevents stale candidate IDs.
        """
        primary_user = tracking_result.primary_user

        if primary_user is None or not primary_user.is_visible:
            self._candidates.clear()
            return

        eligible_people = self._eligible_other_people(
            tracking_result=tracking_result,
            frame_area=frame_area,
        )

        current_ids = {
            person.track_id for person in eligible_people
        }

        for track_id in list(self._candidates):
            if track_id not in current_ids:
                del self._candidates[track_id]

    def _find_confirmed_candidate(
        self,
    ) -> IntrusionCandidate | None:
        confirmed = [
            candidate
            for candidate in self._candidates.values()
            if (
                candidate.consecutive_frames
                >= self.settings.consecutive_frames
                and candidate.visible_duration
                >= self.settings.minimum_visible_seconds
            )
        ]

        if not confirmed:
            return None

        # Prefer the person who has been visible longest. If equal,
        # prefer the larger detection.
        return max(
            confirmed,
            key=lambda candidate: (
                candidate.visible_duration,
                candidate.maximum_area_ratio,
                candidate.confidence,
            ),
        )

    @staticmethod
    def _create_event(
        candidate: IntrusionCandidate,
        timestamp: float,
    ) -> IntrusionEvent:
        return IntrusionEvent(
            track_id=candidate.track_id,
            triggered_at=timestamp,
            visible_duration=candidate.visible_duration,
            consecutive_frames=candidate.consecutive_frames,
            confidence=candidate.confidence,
            maximum_area_ratio=candidate.maximum_area_ratio,
            reason=(
                "An additional person remained visible for "
                "the required duration and consecutive frames."
            ),
        )

    def _cooldown_remaining(self, timestamp: float) -> float:
        if self._last_triggered_at is None:
            return 0.0

        elapsed = timestamp - self._last_triggered_at

        return max(
            0.0,
            self.settings.cooldown_seconds - elapsed,
        )

    def _observation_message(self) -> str:
        candidate = max(
            self._candidates.values(),
            key=lambda item: (
                item.consecutive_frames,
                item.visible_duration,
            ),
        )

        return (
            f"Observing track {candidate.track_id}: "
            f"{candidate.consecutive_frames}/"
            f"{self.settings.consecutive_frames} frames, "
            f"{candidate.visible_duration:.2f}/"
            f"{self.settings.minimum_visible_seconds:.2f} seconds."
        )

    def reset(self) -> None:
        self._candidates.clear()
        self._last_triggered_at = None
        self._last_triggered_track_id = None

        logger.info("Intrusion detector reset.")