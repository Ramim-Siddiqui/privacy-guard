from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from privacy_guard.utils.paths import get_config_path

logger = logging.getLogger(__name__)

SUPPORTED_CAMERA_BACKENDS = ("auto", "dshow", "msmf")
SUPPORTED_PRIVACY_ACTIONS = ("show_desktop",)

# Settings that were renamed. Old configuration files keep working.
_RENAMED_SETTINGS = {
    ("application", "start_minimized"): "start_monitoring_on_launch",
}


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

        if self.backend.lower() not in SUPPORTED_CAMERA_BACKENDS:
            raise ValueError(
                "camera.backend must be one of: "
                f"{', '.join(SUPPORTED_CAMERA_BACKENDS)}."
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
        action = self.action.lower().strip()

        if action not in SUPPORTED_PRIVACY_ACTIONS:
            raise ValueError(
                "privacy.action must be one of: "
                f"{', '.join(SUPPORTED_PRIVACY_ACTIONS)}."
            )


@dataclass(slots=True)
class ApplicationSettings:
    start_monitoring_on_launch: bool = True
    start_with_windows: bool = False
    logging_enabled: bool = True

    def validate(self) -> None:
        """All application options are booleans checked on load."""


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
        self.application.validate()

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return the settings as plain data, in YAML file order."""
        return asdict(self)


_SECTION_TYPES: dict[str, type] = {
    "camera": CameraSettings,
    "detection": DetectionSettings,
    "tracking": TrackingSettings,
    "intrusion": IntrusionSettings,
    "privacy": PrivacySettings,
    "application": ApplicationSettings,
}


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

    return dict(section)


def _coerce_value(
    value: Any,
    expected: Any,
    key: str,
) -> Any:
    """
    Check one YAML value against the type of its default.

    Integers are accepted where a decimal number is expected, so
    `cooldown_seconds: 5` works as well as `cooldown_seconds: 5.0`.
    """
    if isinstance(expected, bool):
        if isinstance(value, bool):
            return value

        raise ValueError(
            f"{key} must be true or false (got {value!r})."
        )

    if isinstance(expected, int):
        if isinstance(value, int) and not isinstance(value, bool):
            return value

        raise ValueError(
            f"{key} must be a whole number (got {value!r})."
        )

    if isinstance(expected, float):
        if isinstance(value, (int, float)) and not isinstance(
            value, bool
        ):
            return float(value)

        raise ValueError(
            f"{key} must be a number (got {value!r})."
        )

    if isinstance(expected, str):
        if isinstance(value, str):
            return value

        raise ValueError(
            f"{key} must be text (got {value!r})."
        )

    return value


def _build_section(
    config_data: dict[str, Any],
    section_name: str,
) -> Any:
    section_type = _SECTION_TYPES[section_name]
    raw_section = _get_section(config_data, section_name)

    for (section, old_name), new_name in _RENAMED_SETTINGS.items():
        if section == section_name and old_name in raw_section:
            value = raw_section.pop(old_name)
            raw_section.setdefault(new_name, value)
            logger.info(
                "Setting %s.%s was renamed to %s.%s.",
                section,
                old_name,
                section,
                new_name,
            )

    defaults = section_type()
    known_names = [item.name for item in fields(section_type)]

    unknown_names = sorted(
        str(name) for name in raw_section if name not in known_names
    )

    if unknown_names:
        raise ValueError(
            f"Unknown setting(s) in '{section_name}': "
            f"{', '.join(unknown_names)}."
        )

    values = {
        name: _coerce_value(
            value=value,
            expected=getattr(defaults, name),
            key=f"{section_name}.{name}",
        )
        for name, value in raw_section.items()
    }

    return section_type(**values)


def settings_from_dict(
    config_data: dict[str, Any],
) -> Settings:
    """Build and validate settings from parsed YAML data."""
    if not isinstance(config_data, dict):
        raise ValueError(
            "The configuration file must contain a "
            "top-level mapping."
        )

    unknown_sections = sorted(
        str(name) for name in config_data if name not in _SECTION_TYPES
    )

    if unknown_sections:
        raise ValueError(
            "Unknown configuration section(s): "
            f"{', '.join(unknown_sections)}."
        )

    settings = Settings(
        **{
            name: _build_section(config_data, name)
            for name in _SECTION_TYPES
        }
    )

    settings.validate()
    return settings


def load_settings(
    config_path: str | Path | None = None,
) -> Settings:
    """
    Load and validate Privacy Guard settings.

    If config_path is not provided, the shared path resolver checks:

    1. PRIVACY_GUARD_CONFIG
    2. The user's Privacy Guard configuration
    3. The bundled config/settings.yaml file

    When none of those files exist, the built-in defaults are used. An
    explicit config_path must exist.
    """
    explicit_path = config_path is not None

    path = (
        Path(config_path).expanduser().resolve()
        if explicit_path
        else get_config_path()
    )

    if not path.exists():
        if explicit_path:
            raise FileNotFoundError(
                f"Configuration file was not found: {path}"
            )

        logger.info(
            "No configuration file was found at %s. "
            "Using built-in defaults.",
            path,
        )

        settings = Settings()
        settings.validate()
        return settings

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

    try:
        return settings_from_dict(raw_config)

    except ValueError as exc:
        raise ValueError(f"{exc} (file: {path})") from exc


def save_settings(
    settings: Settings,
    destination: str | Path,
) -> Path:
    """
    Validate settings and write them to a YAML file.

    The file is written to a temporary name first and then moved into
    place, so a crash never leaves a half-written configuration.
    """
    settings.validate()

    destination_path = Path(destination).expanduser().resolve()
    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = destination_path.with_suffix(
        destination_path.suffix + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as config_file:
            yaml.safe_dump(
                settings.to_dict(),
                config_file,
                sort_keys=False,
                allow_unicode=True,
            )

        temporary_path.replace(destination_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return destination_path
