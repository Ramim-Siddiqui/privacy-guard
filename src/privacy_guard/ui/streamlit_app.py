from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import streamlit as st

from privacy_guard.camera import CameraFrame
from privacy_guard.configuration import load_settings
from privacy_guard.detection import (
    DetectionResult,
    IntrusionResult,
    IntrusionStatus,
    TrackingResult,
)
from privacy_guard.monitoring import (
    MonitoringService,
    MonitoringSnapshot,
    MonitoringStatus,
)
from privacy_guard.utils import setup_logging

logger = logging.getLogger(__name__)

@dataclass(slots=True, frozen=True)
class BufferedFrame:
    jpeg: bytes
    frame_number: int
    timestamp: float


class LatestFrameBuffer:
    """
    Thread-safe storage for the latest annotated camera frame.

    The monitoring thread writes frames here. Streamlit only reads them.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: BufferedFrame | None = None

    def update(
        self,
        frame: CameraFrame,
        detection: DetectionResult,
        tracking: TrackingResult,
        intrusion: IntrusionResult,
    ) -> None:
        annotated = annotate_frame(
            frame=frame,
            detection=detection,
            tracking=tracking,
            intrusion=intrusion,
        )

        success, encoded = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )

        if not success:
            return

        buffered_frame = BufferedFrame(
            jpeg=encoded.tobytes(),
            frame_number=frame.frame_number,
            timestamp=frame.timestamp,
        )

        with self._lock:
            self._frame = buffered_frame

    def get(self) -> BufferedFrame | None:
        with self._lock:
            return self._frame

    def clear(self) -> None:
        with self._lock:
            self._frame = None


def annotate_frame(
    frame: CameraFrame,
    detection: DetectionResult,
    tracking: TrackingResult,
    intrusion: IntrusionResult,
) -> np.ndarray:
    image = frame.image.copy()

    observing_ids = set(intrusion.candidate_track_ids)

    for person in tracking.visible_tracks:
        if person.is_primary:
            color = (0, 200, 0)
            role = "PRIMARY USER"
        elif person.track_id in observing_ids:
            color = (0, 165, 255)
            role = "OBSERVING"
        else:
            color = (0, 0, 255)
            role = "OTHER PERSON"

        box = person.box

        cv2.rectangle(
            image,
            (box.x1, box.y1),
            (box.x2, box.y2),
            color,
            3,
        )

        label = (
            f"ID {person.track_id} | {role} | "
            f"{person.confidence:.0%}"
        )

        draw_label(
            image=image,
            text=label,
            x=box.x1,
            y=box.y1,
            color=color,
        )

        center_x, center_y = person.center

        cv2.circle(
            image,
            (center_x, center_y),
            5,
            color,
            -1,
        )

    status_color = status_bgr_color(intrusion.status)

    status_text = (
        f"{intrusion.status.value.upper()} | "
        f"People: {tracking.visible_person_count} | "
        f"Inference: {detection.inference_time_ms:.1f} ms"
    )

    cv2.rectangle(
        image,
        (0, 0),
        (image.shape[1], 40),
        (20, 20, 20),
        -1,
    )

    cv2.putText(
        image,
        status_text,
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        status_color,
        2,
        cv2.LINE_AA,
    )

    return image


def draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.50
    thickness = 1

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    label_top = max(
        0,
        y - text_height - baseline - 10,
    )
    label_bottom = label_top + text_height + baseline + 10
    label_right = min(
        image.shape[1] - 1,
        x + text_width + 10,
    )

    cv2.rectangle(
        image,
        (x, label_top),
        (label_right, label_bottom),
        color,
        -1,
    )

    cv2.putText(
        image,
        text,
        (x + 5, label_bottom - baseline - 5),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def status_bgr_color(
    status: IntrusionStatus,
) -> tuple[int, int, int]:
    colors = {
        IntrusionStatus.NO_PRIMARY_USER: (0, 215, 255),
        IntrusionStatus.CLEAR: (0, 200, 0),
        IntrusionStatus.OBSERVING: (0, 165, 255),
        IntrusionStatus.TRIGGERED: (0, 0, 255),
        IntrusionStatus.COOLDOWN: (255, 180, 0),
    }

    return colors.get(status, (255, 255, 255))


def create_service() -> MonitoringService:
    settings = load_settings()
    frame_buffer = LatestFrameBuffer()

    service = MonitoringService(
        settings=settings,
        frame_callback=frame_buffer.update,
    )

    st.session_state.frame_buffer = frame_buffer
    return service


def get_service() -> MonitoringService | None:
    return st.session_state.get("monitoring_service")


def initialize_session_state() -> None:
    if "monitoring_service" not in st.session_state:
        st.session_state.monitoring_service = None

    if "frame_buffer" not in st.session_state:
        st.session_state.frame_buffer = LatestFrameBuffer()


def start_monitoring() -> None:
    existing_service = get_service()

    if existing_service is not None and existing_service.is_running:
        return

    # Create a fresh service after an error or completed run. This also
    # reloads settings.yaml.
    service = create_service()
    st.session_state.monitoring_service = service

    service.start()


def stop_monitoring() -> None:
    service = get_service()

    if service is not None:
        service.stop(wait=True)

    frame_buffer = st.session_state.get("frame_buffer")

    if frame_buffer is not None:
        frame_buffer.clear()


def reset_monitoring() -> None:
    service = get_service()

    if service is not None and service.is_running:
        service.stop(wait=True)

    st.session_state.monitoring_service = None
    st.session_state.frame_buffer = LatestFrameBuffer()


def render_sidebar() -> None:
    st.sidebar.header("Privacy Guard")

    service = get_service()
    is_running = service is not None and service.is_running

    start_column, stop_column = st.sidebar.columns(2)

    with start_column:
        st.button(
            "Start",
            type="primary",
            width="stretch",
            disabled=is_running,
            on_click=start_monitoring,
        )

    with stop_column:
        st.button(
            "Stop",
            width="stretch",
            disabled=not is_running,
            on_click=stop_monitoring,
        )

    st.sidebar.button(
        "Reset",
        width="stretch",
        disabled=is_running,
        on_click=reset_monitoring,
    )

    st.sidebar.divider()
    st.sidebar.subheader("How to test")

    st.sidebar.markdown(
        """
1. Sit in front of the camera.
2. Press **Start**.
3. Wait until your box becomes green.
4. Ask another person to walk behind you.
5. Their box should become orange or red.
6. The desktop should appear after confirmation.
"""
    )

    st.sidebar.warning(
        "Starting monitoring can minimize this Streamlit window when "
        "another person is confirmed."
    )


def render_service_status(
    snapshot: MonitoringSnapshot | None,
) -> None:
    if snapshot is None:
        st.info("Press Start to begin camera monitoring.")
        return

    if snapshot.status == MonitoringStatus.ERROR:
        st.error(
            snapshot.last_error
            or "The monitoring service encountered an error."
        )
        return

    status_messages = {
        MonitoringStatus.STOPPED: "Monitoring is stopped.",
        MonitoringStatus.STARTING: "Opening camera and loading model...",
        MonitoringStatus.RUNNING: "Monitoring is active.",
        MonitoringStatus.STOPPING: "Monitoring is stopping...",
    }

    message = status_messages.get(
        snapshot.status,
        snapshot.status.value,
    )

    if snapshot.status == MonitoringStatus.RUNNING:
        st.success(message)
    else:
        st.info(message)


def render_metrics(snapshot: MonitoringSnapshot) -> None:
    intrusion = snapshot.latest_intrusion
    detection = snapshot.latest_detection

    first, second, third, fourth = st.columns(4)

    first.metric(
        "Visible people",
        snapshot.visible_person_count,
    )

    second.metric(
        "Primary track",
        snapshot.primary_track_id
        if snapshot.primary_track_id is not None
        else "Waiting",
    )

    third.metric(
        "Privacy actions",
        snapshot.privacy_actions,
    )

    fourth.metric(
        "Inference",
        (
            f"{detection.inference_time_ms:.1f} ms"
            if detection is not None
            else "—"
        ),
    )

    if intrusion is not None:
        st.caption(intrusion.message)


def render_camera() -> None:
    frame_buffer: LatestFrameBuffer = (
        st.session_state.frame_buffer
    )

    buffered_frame = frame_buffer.get()

    if buffered_frame is None:
        st.info(
            "The camera preview will appear after monitoring starts."
        )
        return

    st.image(
        buffered_frame.jpeg,
        caption=f"Camera frame {buffered_frame.frame_number}",
        width="stretch",
    )


def render_tracks(snapshot: MonitoringSnapshot) -> None:
    tracking = snapshot.latest_tracking

    if tracking is None or not tracking.visible_tracks:
        st.info("No currently visible person tracks.")
        return

    rows = []

    for person in tracking.visible_tracks:
        if person.is_primary:
            role = "Primary user"
        else:
            role = "Other person"

        velocity_x, velocity_y = person.velocity

        rows.append(
            {
                "Track ID": person.track_id,
                "Role": role,
                "Confidence": f"{person.confidence:.1%}",
                "Visible frames": person.visible_frames,
                "Visible seconds": (
                    f"{person.visible_duration:.2f}"
                ),
                "Missing frames": person.missing_frames,
                "Movement X": f"{velocity_x:.1f}",
                "Movement Y": f"{velocity_y:.1f}",
            }
        )

    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
    )


def render_intrusion_details(
    snapshot: MonitoringSnapshot,
) -> None:
    intrusion = snapshot.latest_intrusion

    if intrusion is None:
        st.info("No intrusion decision is available yet.")
        return

    status = intrusion.status.value.replace("_", " ").title()

    first, second, third = st.columns(3)

    first.metric("Decision", status)
    second.metric(
        "Candidate tracks",
        len(intrusion.candidate_track_ids),
    )
    third.metric(
        "Cooldown remaining",
        f"{intrusion.cooldown_remaining:.1f}s",
    )

    if intrusion.status == IntrusionStatus.TRIGGERED:
        st.error(intrusion.message)
    elif intrusion.status == IntrusionStatus.OBSERVING:
        st.warning(intrusion.message)
    elif intrusion.status == IntrusionStatus.CLEAR:
        st.success(intrusion.message)
    else:
        st.info(intrusion.message)


def render_privacy_action(
    snapshot: MonitoringSnapshot,
) -> None:
    action = snapshot.latest_privacy_action

    if action is None:
        st.info("No privacy action has been processed.")
        return

    st.write(f"Status: `{action.status.value}`")
    st.write(action.message)

    if action.error:
        st.error(action.error)


@st.fragment(run_every="250ms")
def render_live_dashboard() -> None:
    service = get_service()

    snapshot = (
        service.get_snapshot()
        if service is not None
        else None
    )

    render_service_status(snapshot)

    if snapshot is None:
        return

    render_metrics(snapshot)

    camera_tab, tracks_tab, decision_tab, action_tab = st.tabs(
        [
            "Camera",
            "Tracked people",
            "Intrusion decision",
            "Desktop action",
        ]
    )

    with camera_tab:
        render_camera()

    with tracks_tab:
        render_tracks(snapshot)

    with decision_tab:
        render_intrusion_details(snapshot)

    with action_tab:
        render_privacy_action(snapshot)


def main() -> None:
    st.set_page_config(
        page_title="Privacy Guard",
        page_icon="🛡️",
        layout="wide",
    )

    try:
        settings = load_settings()

        setup_logging(
            enabled=settings.application.logging_enabled,
            level=logging.INFO,
            console=True,
        )

    except Exception as exc:
        st.error(
            "Privacy Guard could not load its configuration."
        )
        st.exception(exc)
        st.stop()

    initialize_session_state()

    logger.info(
        "Privacy Guard Streamlit interface initialized."
    )

    st.title("Privacy Guard")
    st.caption(
        "Camera-based automatic desktop privacy detector"
    )

    render_sidebar()
    render_live_dashboard()


if __name__ == "__main__":
    main()
