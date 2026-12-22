from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from enum import Enum

from privacy_guard.configuration.settings import TrackingSettings
from privacy_guard.detection.person_detector import (
    BoundingBox,
    DetectionResult,
    PersonDetection,
)

logger = logging.getLogger(__name__)


class TrackStatus(str, Enum):
    ACTIVE = "active"
    MISSING = "missing"
    REMOVED = "removed"


@dataclass(slots=True)
class TrackedPerson:
    track_id: int
    box: BoundingBox
    confidence: float

    first_seen_at: float
    last_seen_at: float

    age_frames: int = 1
    visible_frames: int = 1
    missing_frames: int = 0

    is_primary: bool = False
    status: TrackStatus = TrackStatus.ACTIVE

    previous_centers: list[tuple[int, int]] = field(
        default_factory=list
    )

    @property
    def center(self) -> tuple[int, int]:
        return self.box.center

    @property
    def visible_duration(self) -> float:
        return max(0.0, self.last_seen_at - self.first_seen_at)

    @property
    def is_visible(self) -> bool:
        return (
            self.status == TrackStatus.ACTIVE
            and self.missing_frames == 0
        )

    @property
    def velocity(self) -> tuple[float, float]:
        if len(self.previous_centers) < 2:
            return 0.0, 0.0

        previous_x, previous_y = self.previous_centers[-2]
        current_x, current_y = self.previous_centers[-1]

        return (
            float(current_x - previous_x),
            float(current_y - previous_y),
        )

    def update(
        self,
        detection: PersonDetection,
        timestamp: float,
    ) -> None:
        self.previous_centers.append(detection.center)

        # Only retain recent motion history.
        if len(self.previous_centers) > 10:
            self.previous_centers.pop(0)

        self.box = detection.box
        self.confidence = detection.confidence
        self.last_seen_at = timestamp

        self.age_frames += 1
        self.visible_frames += 1
        self.missing_frames = 0
        self.status = TrackStatus.ACTIVE

    def mark_missing(self) -> None:
        self.age_frames += 1
        self.missing_frames += 1
        self.status = TrackStatus.MISSING

    def snapshot(self) -> TrackedPerson:
        """
        Return an independent copy of this track.

        Tracking results are read by the user interface from another
        thread while the tracker keeps updating its own tracks, so
        results must never share the tracker's mutable objects.
        """
        return replace(
            self,
            previous_centers=list(self.previous_centers),
        )


@dataclass(slots=True, frozen=True)
class TrackingResult:
    tracks: tuple[TrackedPerson, ...]
    primary_track_id: int | None
    frame_number: int | None
    timestamp: float

    @property
    def primary_user(self) -> TrackedPerson | None:
        if self.primary_track_id is None:
            return None

        for track in self.tracks:
            if track.track_id == self.primary_track_id:
                return track

        return None

    @property
    def visible_tracks(self) -> tuple[TrackedPerson, ...]:
        return tuple(
            track for track in self.tracks
            if track.is_visible
        )

    @property
    def other_people(self) -> tuple[TrackedPerson, ...]:
        return tuple(
            track for track in self.visible_tracks
            if not track.is_primary
        )

    @property
    def visible_person_count(self) -> int:
        return len(self.visible_tracks)

    @property
    def has_other_people(self) -> bool:
        return len(self.other_people) > 0


class PersonTracker:
    """
    Lightweight person tracker using bounding-box overlap and distance.

    It keeps a stable track ID for each person and automatically selects
    the main computer user as the primary track.
    """

    def __init__(self, settings: TrackingSettings) -> None:
        self.settings = settings

        self._tracks: dict[int, TrackedPerson] = {}
        self._next_track_id = 1

        self._primary_track_id: int | None = None
        self._primary_candidate_id: int | None = None
        self._primary_candidate_frames = 0

    @property
    def primary_track_id(self) -> int | None:
        return self._primary_track_id

    def update(
        self,
        detection_result: DetectionResult,
    ) -> TrackingResult:
        detections = list(detection_result.detections)

        active_tracks = [
            track for track in self._tracks.values()
            if track.status != TrackStatus.REMOVED
        ]

        matches, unmatched_track_ids, unmatched_detection_indices = (
            self._match_tracks(
                tracks=active_tracks,
                detections=detections,
                frame_width=detection_result.frame_width,
                frame_height=detection_result.frame_height,
            )
        )

        # Update tracks matched to current detections.
        for track_id, detection_index in matches:
            track = self._tracks[track_id]
            detection = detections[detection_index]

            track.update(
                detection=detection,
                timestamp=detection_result.timestamp,
            )

        # Temporarily retain unmatched tracks.
        for track_id in unmatched_track_ids:
            track = self._tracks[track_id]
            track.mark_missing()

            if (
                track.missing_frames
                > self.settings.maximum_missing_frames
            ):
                track.status = TrackStatus.REMOVED

                if track.track_id == self._primary_track_id:
                    logger.warning(
                        "Primary user track %s was lost.",
                        track.track_id,
                    )

        # Create tracks for newly detected people.
        for detection_index in unmatched_detection_indices:
            self._create_track(
                detection=detections[detection_index],
                timestamp=detection_result.timestamp,
            )

        self._remove_expired_tracks()
        self._update_primary_user(
            frame_width=detection_result.frame_width,
            frame_height=detection_result.frame_height,
        )

        tracks = tuple(
            track.snapshot()
            for track in sorted(
                self._tracks.values(),
                key=lambda track: track.track_id,
            )
        )

        return TrackingResult(
            tracks=tracks,
            primary_track_id=self._primary_track_id,
            frame_number=detection_result.frame_number,
            timestamp=detection_result.timestamp,
        )

    def _create_track(
        self,
        detection: PersonDetection,
        timestamp: float,
    ) -> TrackedPerson:
        track = TrackedPerson(
            track_id=self._next_track_id,
            box=detection.box,
            confidence=detection.confidence,
            first_seen_at=timestamp,
            last_seen_at=timestamp,
            previous_centers=[detection.center],
        )

        self._tracks[track.track_id] = track
        self._next_track_id += 1

        logger.debug("Created person track %s.", track.track_id)
        return track

    def _match_tracks(
        self,
        tracks: list[TrackedPerson],
        detections: list[PersonDetection],
        frame_width: int,
        frame_height: int,
    ) -> tuple[
        list[tuple[int, int]],
        set[int],
        set[int],
    ]:
        unmatched_track_ids = {
            track.track_id for track in tracks
        }
        unmatched_detection_indices = set(range(len(detections)))
        matches: list[tuple[int, int]] = []

        possible_matches: list[
            tuple[float, int, int]
        ] = []

        for track in tracks:
            for detection_index, detection in enumerate(detections):
                iou = self._calculate_iou(
                    track.box,
                    detection.box,
                )

                center_distance = self._normalized_center_distance(
                    track.box,
                    detection.box,
                    frame_width,
                    frame_height,
                )

                valid_match = (
                    iou >= self.settings.minimum_iou
                    or center_distance
                    <= self.settings.maximum_center_distance
                )

                if not valid_match:
                    continue

                # Lower cost represents a better match.
                cost = (1.0 - iou) + center_distance

                # Missing tracks are slightly less preferable.
                cost += track.missing_frames * 0.05

                possible_matches.append(
                    (
                        cost,
                        track.track_id,
                        detection_index,
                    )
                )

        possible_matches.sort(key=lambda item: item[0])

        for _, track_id, detection_index in possible_matches:
            if track_id not in unmatched_track_ids:
                continue

            if detection_index not in unmatched_detection_indices:
                continue

            matches.append((track_id, detection_index))
            unmatched_track_ids.remove(track_id)
            unmatched_detection_indices.remove(detection_index)

        return (
            matches,
            unmatched_track_ids,
            unmatched_detection_indices,
        )

    def _update_primary_user(
        self,
        frame_width: int,
        frame_height: int,
    ) -> None:
        # Keep the current primary user while their track still exists.
        if self._primary_track_id is not None:
            current_primary = self._tracks.get(
                self._primary_track_id
            )

            if current_primary is not None:
                for track in self._tracks.values():
                    track.is_primary = (
                        track.track_id
                        == self._primary_track_id
                    )
                return

            self._primary_track_id = None

        visible_tracks = [
            track for track in self._tracks.values()
            if track.is_visible
        ]

        if not visible_tracks:
            self._primary_candidate_id = None
            self._primary_candidate_frames = 0
            return

        candidate = max(
            visible_tracks,
            key=lambda track: self._primary_score(
                track=track,
                frame_width=frame_width,
                frame_height=frame_height,
            ),
        )

        if candidate.track_id == self._primary_candidate_id:
            self._primary_candidate_frames += 1
        else:
            self._primary_candidate_id = candidate.track_id
            self._primary_candidate_frames = 1

        if (
            self._primary_candidate_frames
            >= self.settings.primary_confirmation_frames
        ):
            self._primary_track_id = candidate.track_id

            for track in self._tracks.values():
                track.is_primary = (
                    track.track_id
                    == self._primary_track_id
                )

            logger.info(
                "Track %s selected as the primary user.",
                self._primary_track_id,
            )

    def _primary_score(
        self,
        track: TrackedPerson,
        frame_width: int,
        frame_height: int,
    ) -> float:
        frame_area = max(1, frame_width * frame_height)
        size_score = min(1.0, track.box.area / frame_area)

        frame_center_x = frame_width / 2
        frame_center_y = frame_height / 2

        track_center_x, track_center_y = track.center

        distance = math.hypot(
            track_center_x - frame_center_x,
            track_center_y - frame_center_y,
        )

        maximum_distance = max(
            1.0,
            math.hypot(frame_center_x, frame_center_y),
        )

        center_score = 1.0 - min(
            1.0,
            distance / maximum_distance,
        )

        return (
            size_score * self.settings.primary_size_weight
            + center_score
            * self.settings.primary_center_weight
        )

    def _remove_expired_tracks(self) -> None:
        removed_ids = [
            track_id
            for track_id, track in self._tracks.items()
            if track.status == TrackStatus.REMOVED
        ]

        for track_id in removed_ids:
            del self._tracks[track_id]

            if track_id == self._primary_candidate_id:
                self._primary_candidate_id = None
                self._primary_candidate_frames = 0

    @staticmethod
    def _calculate_iou(
        first: BoundingBox,
        second: BoundingBox,
    ) -> float:
        intersection_x1 = max(first.x1, second.x1)
        intersection_y1 = max(first.y1, second.y1)
        intersection_x2 = min(first.x2, second.x2)
        intersection_y2 = min(first.y2, second.y2)

        intersection_width = max(
            0,
            intersection_x2 - intersection_x1,
        )
        intersection_height = max(
            0,
            intersection_y2 - intersection_y1,
        )

        intersection_area = (
            intersection_width * intersection_height
        )

        union_area = (
            first.area
            + second.area
            - intersection_area
        )

        if union_area <= 0:
            return 0.0

        return intersection_area / union_area

    @staticmethod
    def _normalized_center_distance(
        first: BoundingBox,
        second: BoundingBox,
        frame_width: int,
        frame_height: int,
    ) -> float:
        first_x, first_y = first.center
        second_x, second_y = second.center

        pixel_distance = math.hypot(
            first_x - second_x,
            first_y - second_y,
        )

        frame_diagonal = max(
            1.0,
            math.hypot(frame_width, frame_height),
        )

        return pixel_distance / frame_diagonal

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

        self._primary_track_id = None
        self._primary_candidate_id = None
        self._primary_candidate_frames = 0

        logger.info("Person tracker reset.")
