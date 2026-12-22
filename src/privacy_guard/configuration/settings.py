from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from privacy_guard.utils.paths import get_config_path


@dataclass(slots=True)
class CameraSettings:
    device_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 10
    backend: str = "auto"
    warmup_frames: int = 10
    reconnect_attempts: int = 3

    def validate(self) -> None:
        if self.device_index < 0:
            raise ValueError(
                "camera.device_index cannot be negative."
            )

        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                "Camera width and height must be greater than zero."
            )

        if self.target_fps <= 0:
            raise ValueError(
                "camera.target_fps must be greater than zero."
            )

        if self.warmup_frames < 0:
            raise ValueError(
                "camera.warmup_frames cannot be negative."
            )

        if self.reconnect_attempts < 0:
            raise ValueError(
                "camera.reconnect_attempts cannot be negative."
            )

        supported_backends = {
            "auto",
            "dshow",
            "msmf",
        }

        if self.backend.lower() not in supported_backends:
            raise ValueError(
                "camera.backend must be one of: "
                "auto, dshow, msmf."
            )


@dataclass(slots=True)
class DetectionSettings:
    model: str = "yolo11n.pt"
    confidence: float = 0.50
    person_class_id: int = 0
    inference_interval: int = 2

    def validate(self) -> None:
        if not self.model.strip():
            raise ValueError(
                "detection.model cannot be empty."
            )

        if not 0.0 < self.confidence <= 1.0:
            raise ValueError(
                "detection.confidence must be between 0 and 1."
            )

        if self.person_class_id < 0:
            raise ValueError(
                "detection.person_class_id cannot be negative."
            )

        if self.inference_interval <= 0:
            raise ValueError(
                "detection.inference_interval must be "
                "greater than zero."
            )


@dataclass(slots=True)
class TrackingSettings:
    minimum_iou: float = 0.15
    maximum_center_distance: float = 0.25
    maximum_missing_frames: int = 8
    primary_confirmation_frames: int = 5
    primary_center_weight: float = 0.40
    primary_size_weight: float = 0.60

    def validate(self) -> None:
        if not 0.0 <= self.minimum_iou <= 1.0:
            raise ValueError(
                "tracking.minimum_iou must be between 0 and 1."
            )

        if not 0.0 < self.maximum_center_distance <= 1.0:
            raise ValueError(
                "tracking.maximum_center_distance must be "
                "between 0 and 1."
            )

        if self.maximum_missing_frames < 0:
            raise ValueError(
                "tracking.maximum_missing_frames cannot be negative."
            )

        if self.primary_confirmation_frames <= 0:
            raise ValueError(
                "tracking.primary_confirmation_frames must be "
                "greater than zero."
            )

        if self.primary_center_weight < 0:
            raise ValueError(
                "tracking.primary_center_weight cannot be negative."
            )

        if self.primary_size_weight < 0:
            raise ValueError(
                "tracking.primary_size_weight cannot be negative."
            )

        total_weight = (
            self.primary_center_weight
            + self.primary_size_weight
        )

        if total_weight <= 0:
            raise ValueError(
                "At least one primary-user weight must be "
                "greater than zero."
            )


@dataclass(slots=True)
class IntrusionSettings:
    consecutive_frames: int = 4
    minimum_visible_seconds: float = 0.5
    cooldown_seconds: float = 5.0
    ignore_small_detections: bool = True
    minimum_box_area_ratio: float = 0.015

    def validate(self) -> None:
        if self.consecutive_frames <= 0:
            raise ValueError(
                "intrusion.consecutive_frames must be "
                "greater than zero."
            )

        if self.minimum_visible_seconds < 0:
            raise ValueError(
                "intrusion.minimum_visible_seconds cannot be negative."
            )

        if self.cooldown_seconds < 0:
            raise ValueError(
                "intrusion.cooldown_seconds cannot be negative."
            )

        if not 0.0 <= self.minimum_box_area_ratio <= 1.0:
            raise ValueError(
                "intrusion.minimum_box_area_ratio must be "
                "between 0 and 1."
            )


@dataclass(slots=True)
class PrivacySettings:
    action: str = "show_desktop"
    save_snapshot: bool = False
    play_sound: bool = False

    def validate(self) -> None:
        supported_actions = {"show_desktop"}
        action = self.action.lower().strip()

        if action not in supported_actions:
            raise ValueError(
                "privacy.action must currently be 'show_desktop'."
            )


@dataclass(slots=True)
class ApplicationSettings:
    start_minimized: bool = True
    start_with_windows: bool = False
    logging_enabled: bool = True


@dataclass(slots=True)
class Settings:
    camera: CameraSettings = field(
        default_factory=CameraSettings
    )
    detection: DetectionSettings = field(
        default_factory=DetectionSettings
    )
    tracking: TrackingSettings = field(
        default_factory=TrackingSettings
    )
    intrusion: IntrusionSettings = field(
        default_factory=IntrusionSettings
    )
    privacy: PrivacySettings = field(
        default_factory=PrivacySettings
    )
    application: ApplicationSettings = field(
        default_factory=ApplicationSettings
    )

    def validate(self) -> None:
        self.camera.validate()
        self.detection.validate()
        self.tracking.validate()
        self.intrusion.validate()
        self.privacy.validate()


def _get_section(
    config_data: dict[str, Any],
    section_name: str,
) -> dict[str, Any]:
    section = config_data.get(section_name, {})

    if section is None:
        return {}

    if not isinstance(section, dict):
        raise ValueError(
            f"Configuration section '{section_name}' "
            "must be a mapping."
        )

    return section


def load_settings(
    config_path: str | Path | None = None,
) -> Settings:
    """
    Load and validate Privacy Guard settings.

    If config_path is not provided, the shared path resolver checks:

    1. PRIVACY_GUARD_CONFIG
    2. The user's Privacy Guard configuration
    3. The bundled config/settings.yaml file
    """
    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else get_config_path()
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file was not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Configuration path is not a file: {path}"
        )

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as config_file:
            raw_config = yaml.safe_load(config_file) or {}

    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML configuration in {path}: {exc}"
        ) from exc

    except OSError as exc:
        raise OSError(
            f"Could not read configuration file {path}: {exc}"
        ) from exc

    if not isinstance(raw_config, dict):
        raise ValueError(
            "The configuration file must contain a "
            "top-level mapping."
        )

    try:
        settings = Settings(
            camera=CameraSettings(
                **_get_section(raw_config, "camera")
            ),
            detection=DetectionSettings(
                **_get_section(raw_config, "detection")
            ),
            tracking=TrackingSettings(
                **_get_section(raw_config, "tracking")
            ),
            intrusion=IntrusionSettings(
                **_get_section(raw_config, "intrusion")
            ),
            privacy=PrivacySettings(
                **_get_section(raw_config, "privacy")
            ),
            application=ApplicationSettings(
                **_get_section(raw_config, "application")
            ),
        )

    except TypeError as exc:
        raise ValueError(
            f"Unknown or invalid configuration setting: {exc}"
        ) from exc

    settings.validate()
    return settings