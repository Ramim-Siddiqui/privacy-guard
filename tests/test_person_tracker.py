from __future__ import annotations

from helpers import detections, onlooker, person, user

from privacy_guard.configuration import TrackingSettings
from privacy_guard.detection import PersonTracker, TrackStatus


def make_tracker(**overrides) -> PersonTracker:
    settings = TrackingSettings(primary_confirmation_frames=3, **overrides)
    settings.validate()
    return PersonTracker(settings)


def test_primary_user_is_confirmed_after_enough_frames():
    tracker = make_tracker()

    first = tracker.update(detections(user(), timestamp=0.0))
    second = tracker.update(detections(user(), timestamp=0.1))
    third = tracker.update(detections(user(), timestamp=0.2))

    assert first.primary_track_id is None
    assert second.primary_track_id is None
    assert third.primary_track_id == 1
    assert third.primary_user is not None
    assert third.primary_user.is_primary


def test_large_central_person_is_chosen_over_a_small_side_person():
    tracker = make_tracker()

    for step in range(3):
        result = tracker.update(
            detections(onlooker(), user(), timestamp=step * 0.1)
        )

    assert result.primary_user is not None
    assert result.primary_user.box == user().box
    assert [track.box for track in result.other_people] == [onlooker().box]


def test_track_ids_stay_stable_while_people_move():
    tracker = make_tracker()

    tracker.update(detections(user(), onlooker(), timestamp=0.0))
    result = tracker.update(
        detections(
            person(210, 105, 450, 480),
            person(490, 125, 590, 335),
            timestamp=0.1,
        )
    )

    ids_by_x = {track.box.x1: track.track_id for track in result.tracks}

    assert ids_by_x == {210: 1, 490: 2}


def test_lost_track_is_kept_briefly_then_removed():
    tracker = make_tracker(maximum_missing_frames=2)

    tracker.update(detections(user(), timestamp=0.0))

    missing_once = tracker.update(detections(timestamp=0.1))
    missing_twice = tracker.update(detections(timestamp=0.2))
    removed = tracker.update(detections(timestamp=0.3))

    assert missing_once.tracks[0].status == TrackStatus.MISSING
    assert not missing_once.tracks[0].is_visible
    assert missing_twice.tracks[0].missing_frames == 2
    assert removed.tracks == ()


def test_results_are_copies_that_later_updates_do_not_change():
    tracker = make_tracker()

    earlier = tracker.update(detections(user(), timestamp=0.0))
    earlier_track = earlier.tracks[0]

    for step in range(1, 5):
        tracker.update(detections(user(), timestamp=step * 0.1))

    assert earlier_track.visible_frames == 1
    assert earlier_track.is_primary is False
    assert earlier_track.previous_centers == [user().center]
    assert earlier_track is not tracker._tracks[1]


def test_reset_forgets_tracks_and_primary_user():
    tracker = make_tracker()

    for step in range(3):
        tracker.update(detections(user(), timestamp=step * 0.1))

    tracker.reset()
    result = tracker.update(detections(user(), timestamp=1.0))

    assert result.primary_track_id is None
    assert [track.track_id for track in result.tracks] == [1]
