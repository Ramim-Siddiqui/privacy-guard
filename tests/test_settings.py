from __future__ import annotations

import pytest

from privacy_guard.configuration import (
    Settings,
    load_settings,
    save_settings,
)
from privacy_guard.configuration import settings as settings_module
from privacy_guard.utils import get_bundled_config_path


def write_config(path, text: str):
    path.write_text(text, encoding="utf-8")
    return path


def test_bundled_config_matches_built_in_defaults():
    # The YAML file and the dataclass defaults must describe the same
    # behaviour, because the defaults are used when no file exists.
    assert load_settings(get_bundled_config_path()) == Settings()


def test_defaults_are_used_when_no_config_file_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(
        settings_module,
        "get_config_path",
        lambda: tmp_path / "missing.yaml",
    )

    assert load_settings() == Settings()


def test_explicit_missing_path_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")


def test_partial_config_keeps_defaults_for_other_values(tmp_path):
    path = write_config(
        tmp_path / "settings.yaml",
        "camera:\n  device_index: 1\n",
    )

    settings = load_settings(path)

    assert settings.camera.device_index == 1
    assert settings.camera.width == Settings().camera.width
    assert settings.intrusion == Settings().intrusion


def test_whole_numbers_are_accepted_for_decimal_settings(tmp_path):
    path = write_config(
        tmp_path / "settings.yaml",
        "intrusion:\n  cooldown_seconds: 5\n",
    )

    cooldown = load_settings(path).intrusion.cooldown_seconds

    assert cooldown == 5.0
    assert isinstance(cooldown, float)


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("camera:\n  width: '640'\n", "camera.width must be a whole number"),
        ("camera:\n  device_index: true\n", "camera.device_index"),
        ("privacy:\n  play_sound: 'yes'\n", "privacy.play_sound must be true or false"),
        ("detection:\n  confidence: high\n", "detection.confidence must be a number"),
        ("detection:\n  model: 11\n", "detection.model must be text"),
        ("camera:\n  colour: red\n", "Unknown setting(s) in 'camera': colour"),
        ("cameras:\n  width: 640\n", "Unknown configuration section(s): cameras"),
        ("camera: [1, 2]\n", "must be a mapping"),
        ("detection:\n  confidence: 1.5\n", "between 0 and 1"),
        ("camera:\n  backend: v4l2\n", "camera.backend must be one of"),
    ],
)
def test_invalid_values_give_clear_errors(tmp_path, yaml_text, message):
    path = write_config(tmp_path / "settings.yaml", yaml_text)

    with pytest.raises(ValueError) as error:
        load_settings(path)

    assert message in str(error.value)
    assert str(path) in str(error.value)


def test_invalid_yaml_is_reported(tmp_path):
    path = write_config(tmp_path / "settings.yaml", "camera: [unclosed\n")

    with pytest.raises(ValueError, match="Invalid YAML"):
        load_settings(path)


def test_renamed_setting_from_older_files_still_works(tmp_path):
    path = write_config(
        tmp_path / "settings.yaml",
        "application:\n  start_minimized: false\n",
    )

    settings = load_settings(path)

    assert settings.application.start_monitoring_on_launch is False


def test_save_and_load_round_trip(tmp_path):
    settings = Settings()
    settings.camera.device_index = 2
    settings.intrusion.cooldown_seconds = 12.5
    settings.privacy.play_sound = True
    settings.application.start_with_windows = True

    destination = tmp_path / "nested" / "settings.yaml"
    written = save_settings(settings, destination)

    assert written == destination.resolve()
    assert load_settings(destination) == settings
    assert not destination.with_suffix(".yaml.tmp").exists()


def test_invalid_settings_are_not_saved(tmp_path):
    settings = Settings()
    settings.detection.confidence = 0

    destination = tmp_path / "settings.yaml"

    with pytest.raises(ValueError):
        save_settings(settings, destination)

    assert not destination.exists()
