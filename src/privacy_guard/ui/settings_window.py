from __future__ import annotations

import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from privacy_guard.configuration import (
    ApplicationSettings,
    CameraSettings,
    DetectionSettings,
    IntrusionSettings,
    PrivacySettings,
    Settings,
    TrackingSettings,
    load_settings,
)
from privacy_guard.configuration import save_settings as write_settings_file
from privacy_guard.utils import (
    get_bundled_config_path,
    get_config_path,
    get_user_config_path,
)

logger = logging.getLogger(__name__)


class SettingsWindow(QDialog):
    """
    Qt settings editor for Privacy Guard.

    Settings are always saved to the user's writable configuration file.
    The bundled settings file remains unchanged.
    """

    settings_saved = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Privacy Guard Settings")
        self.setMinimumSize(620, 650)
        self.resize(680, 720)

        self._build_ui()
        self.load_current_settings()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)

        description = QLabel(
            "Adjust detection and privacy settings. "
            "Restart monitoring after saving for all changes "
            "to take effect."
        )
        description.setWordWrap(True)

        root_layout.addWidget(description)

        self.tabs = QTabWidget()
        self.tabs.addTab(
            self._create_camera_tab(),
            "Camera",
        )
        self.tabs.addTab(
            self._create_detection_tab(),
            "Detection",
        )
        self.tabs.addTab(
            self._create_tracking_tab(),
            "Tracking",
        )
        self.tabs.addTab(
            self._create_intrusion_tab(),
            "Intrusion",
        )
        self.tabs.addTab(
            self._create_privacy_tab(),
            "Privacy",
        )
        self.tabs.addTab(
            self._create_application_tab(),
            "Application",
        )

        root_layout.addWidget(self.tabs)

        self.config_path_label = QLabel()
        self.config_path_label.setWordWrap(True)
        self.config_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        root_layout.addWidget(self.config_path_label)

        utility_layout = QVBoxLayout()

        self.restore_defaults_button = QPushButton(
            "Load bundled defaults"
        )
        self.restore_defaults_button.clicked.connect(
            self.load_bundled_defaults
        )

        self.reload_button = QPushButton(
            "Reload current settings"
        )
        self.reload_button.clicked.connect(
            self.load_current_settings
        )

        utility_layout.addWidget(
            self.restore_defaults_button
        )
        utility_layout.addWidget(self.reload_button)

        root_layout.addLayout(utility_layout)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(
            self.save_settings
        )
        self.button_box.rejected.connect(self.reject)

        root_layout.addWidget(self.button_box)

    def _create_camera_tab(self) -> QWidget:
        page, form = self._form_page()

        self.camera_device_index = QSpinBox()
        self.camera_device_index.setRange(0, 20)

        self.camera_width = QSpinBox()
        self.camera_width.setRange(160, 7680)
        self.camera_width.setSingleStep(160)

        self.camera_height = QSpinBox()
        self.camera_height.setRange(120, 4320)
        self.camera_height.setSingleStep(120)

        self.camera_fps = QSpinBox()
        self.camera_fps.setRange(1, 120)

        self.camera_backend = QComboBox()
        self.camera_backend.addItems(
            ["auto", "dshow", "msmf"]
        )

        self.camera_warmup_frames = QSpinBox()
        self.camera_warmup_frames.setRange(0, 300)

        self.camera_reconnect_attempts = QSpinBox()
        self.camera_reconnect_attempts.setRange(0, 20)

        form.addRow(
            "Camera index:",
            self.camera_device_index,
        )
        form.addRow("Width:", self.camera_width)
        form.addRow("Height:", self.camera_height)
        form.addRow("Target FPS:", self.camera_fps)
        form.addRow("Windows backend:", self.camera_backend)
        form.addRow(
            "Warm-up frames:",
            self.camera_warmup_frames,
        )
        form.addRow(
            "Reconnect attempts:",
            self.camera_reconnect_attempts,
        )

        return page

    def _create_detection_tab(self) -> QWidget:
        page, form = self._form_page()

        self.detection_model = QLineEdit()
        self.detection_model.setPlaceholderText(
            "yolo11n.pt"
        )

        self.detection_confidence = self._double_spin(
            minimum=0.01,
            maximum=1.0,
            step=0.05,
            decimals=2,
        )

        self.person_class_id = QSpinBox()
        self.person_class_id.setRange(0, 10000)

        self.inference_interval = QSpinBox()
        self.inference_interval.setRange(1, 60)

        form.addRow("YOLO model:", self.detection_model)
        form.addRow(
            "Confidence:",
            self.detection_confidence,
        )
        form.addRow(
            "Person class ID:",
            self.person_class_id,
        )
        form.addRow(
            "Inference interval:",
            self.inference_interval,
        )

        return page

    def _create_tracking_tab(self) -> QWidget:
        page, form = self._form_page()

        self.minimum_iou = self._double_spin(
            0.0,
            1.0,
            0.05,
            2,
        )

        self.maximum_center_distance = self._double_spin(
            0.01,
            1.0,
            0.05,
            2,
        )

        self.maximum_missing_frames = QSpinBox()
        self.maximum_missing_frames.setRange(0, 300)

        self.primary_confirmation_frames = QSpinBox()
        self.primary_confirmation_frames.setRange(1, 300)

        self.primary_center_weight = self._double_spin(
            0.0,
            10.0,
            0.10,
            2,
        )

        self.primary_size_weight = self._double_spin(
            0.0,
            10.0,
            0.10,
            2,
        )

        form.addRow("Minimum IoU:", self.minimum_iou)
        form.addRow(
            "Maximum center distance:",
            self.maximum_center_distance,
        )
        form.addRow(
            "Maximum missing frames:",
            self.maximum_missing_frames,
        )
        form.addRow(
            "Primary confirmation frames:",
            self.primary_confirmation_frames,
        )
        form.addRow(
            "Primary center weight:",
            self.primary_center_weight,
        )
        form.addRow(
            "Primary size weight:",
            self.primary_size_weight,
        )

        return page

    def _create_intrusion_tab(self) -> QWidget:
        page, form = self._form_page()

        self.consecutive_frames = QSpinBox()
        self.consecutive_frames.setRange(1, 300)

        self.minimum_visible_seconds = self._double_spin(
            0.0,
            60.0,
            0.10,
            2,
        )

        self.cooldown_seconds = self._double_spin(
            0.0,
            3600.0,
            1.0,
            1,
        )

        self.ignore_small_detections = QCheckBox(
            "Ignore very small person detections"
        )

        self.minimum_box_area_ratio = self._double_spin(
            0.0,
            1.0,
            0.005,
            3,
        )

        form.addRow(
            "Consecutive frames:",
            self.consecutive_frames,
        )
        form.addRow(
            "Minimum visible seconds:",
            self.minimum_visible_seconds,
        )
        form.addRow(
            "Cooldown seconds:",
            self.cooldown_seconds,
        )
        form.addRow(self.ignore_small_detections)
        form.addRow(
            "Minimum box-area ratio:",
            self.minimum_box_area_ratio,
        )

        return page

    def _create_privacy_tab(self) -> QWidget:
        page, form = self._form_page()

        self.privacy_action = QComboBox()
        self.privacy_action.addItem("Show desktop", "show_desktop")

        self.save_snapshot = QCheckBox(
            "Save a camera snapshot when triggered"
        )

        self.play_sound = QCheckBox(
            "Play a Windows notification sound"
        )

        form.addRow("Privacy action:", self.privacy_action)
        form.addRow(self.save_snapshot)
        form.addRow(self.play_sound)

        return page

    def _create_application_tab(self) -> QWidget:
        page, form = self._form_page()

        self.start_monitoring_on_launch = QCheckBox(
            "Start monitoring when the tray application opens"
        )

        self.start_with_windows = QCheckBox(
            "Start Privacy Guard when I sign in to Windows"
        )
        self.start_with_windows.setToolTip(
            "Adds Privacy Guard to your Windows startup apps. "
            "No administrator rights are needed."
        )

        self.logging_enabled = QCheckBox(
            "Enable application logging"
        )

        form.addRow(self.start_monitoring_on_launch)
        form.addRow(self.start_with_windows)
        form.addRow(self.logging_enabled)

        return page

    @staticmethod
    def _form_page() -> tuple[QWidget, QFormLayout]:
        content = QWidget()
        form = QFormLayout(content)
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(scroll)

        return page, form

    @staticmethod
    def _double_spin(
        minimum: float,
        maximum: float,
        step: float,
        decimals: int,
    ) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setDecimals(decimals)
        return widget

    def load_current_settings(self) -> None:
        try:
            settings = load_settings()
            self._populate(settings)

            self.config_path_label.setText(
                f"Current configuration: {get_config_path()}"
            )

        except Exception as exc:
            logger.exception(
                "Could not load current settings."
            )

            QMessageBox.critical(
                self,
                "Settings error",
                f"Could not load settings:\n\n{exc}",
            )

    def load_bundled_defaults(self) -> None:
        bundled_path = get_bundled_config_path()

        try:
            settings = load_settings(bundled_path)
            self._populate(settings)

            self.config_path_label.setText(
                "Bundled defaults loaded. Press Save to apply them "
                f"to:\n{get_user_config_path()}"
            )

        except Exception as exc:
            logger.exception(
                "Could not load bundled default settings."
            )

            QMessageBox.critical(
                self,
                "Settings error",
                f"Could not load bundled defaults:\n\n{exc}",
            )

    def _populate(self, settings: Settings) -> None:
        camera = settings.camera
        detection = settings.detection
        tracking = settings.tracking
        intrusion = settings.intrusion
        privacy = settings.privacy
        application = settings.application

        self.camera_device_index.setValue(
            camera.device_index
        )
        self.camera_width.setValue(camera.width)
        self.camera_height.setValue(camera.height)
        self.camera_fps.setValue(camera.target_fps)

        backend_index = self.camera_backend.findText(
            camera.backend.lower()
        )
        self.camera_backend.setCurrentIndex(
            max(0, backend_index)
        )

        self.camera_warmup_frames.setValue(
            camera.warmup_frames
        )
        self.camera_reconnect_attempts.setValue(
            camera.reconnect_attempts
        )

        self.detection_model.setText(detection.model)
        self.detection_confidence.setValue(
            detection.confidence
        )
        self.person_class_id.setValue(
            detection.person_class_id
        )
        self.inference_interval.setValue(
            detection.inference_interval
        )

        self.minimum_iou.setValue(tracking.minimum_iou)
        self.maximum_center_distance.setValue(
            tracking.maximum_center_distance
        )
        self.maximum_missing_frames.setValue(
            tracking.maximum_missing_frames
        )
        self.primary_confirmation_frames.setValue(
            tracking.primary_confirmation_frames
        )
        self.primary_center_weight.setValue(
            tracking.primary_center_weight
        )
        self.primary_size_weight.setValue(
            tracking.primary_size_weight
        )

        self.consecutive_frames.setValue(
            intrusion.consecutive_frames
        )
        self.minimum_visible_seconds.setValue(
            intrusion.minimum_visible_seconds
        )
        self.cooldown_seconds.setValue(
            intrusion.cooldown_seconds
        )
        self.ignore_small_detections.setChecked(
            intrusion.ignore_small_detections
        )
        self.minimum_box_area_ratio.setValue(
            intrusion.minimum_box_area_ratio
        )

        action_index = self.privacy_action.findData(
            privacy.action
        )
        self.privacy_action.setCurrentIndex(
            max(0, action_index)
        )

        self.save_snapshot.setChecked(
            privacy.save_snapshot
        )
        self.play_sound.setChecked(privacy.play_sound)

        self.start_monitoring_on_launch.setChecked(
            application.start_monitoring_on_launch
        )
        self.start_with_windows.setChecked(
            application.start_with_windows
        )
        self.logging_enabled.setChecked(
            application.logging_enabled
        )

    def _collect(self) -> Settings:
        settings = Settings(
            camera=CameraSettings(
                device_index=self.camera_device_index.value(),
                width=self.camera_width.value(),
                height=self.camera_height.value(),
                target_fps=self.camera_fps.value(),
                backend=self.camera_backend.currentText(),
                warmup_frames=self.camera_warmup_frames.value(),
                reconnect_attempts=(
                    self.camera_reconnect_attempts.value()
                ),
            ),
            detection=DetectionSettings(
                model=self.detection_model.text().strip(),
                confidence=self.detection_confidence.value(),
                person_class_id=self.person_class_id.value(),
                inference_interval=self.inference_interval.value(),
            ),
            tracking=TrackingSettings(
                minimum_iou=self.minimum_iou.value(),
                maximum_center_distance=(
                    self.maximum_center_distance.value()
                ),
                maximum_missing_frames=(
                    self.maximum_missing_frames.value()
                ),
                primary_confirmation_frames=(
                    self.primary_confirmation_frames.value()
                ),
                primary_center_weight=(
                    self.primary_center_weight.value()
                ),
                primary_size_weight=(
                    self.primary_size_weight.value()
                ),
            ),
            intrusion=IntrusionSettings(
                consecutive_frames=self.consecutive_frames.value(),
                minimum_visible_seconds=(
                    self.minimum_visible_seconds.value()
                ),
                cooldown_seconds=self.cooldown_seconds.value(),
                ignore_small_detections=(
                    self.ignore_small_detections.isChecked()
                ),
                minimum_box_area_ratio=(
                    self.minimum_box_area_ratio.value()
                ),
            ),
            privacy=PrivacySettings(
                action=str(
                    self.privacy_action.currentData()
                ),
                save_snapshot=self.save_snapshot.isChecked(),
                play_sound=self.play_sound.isChecked(),
            ),
            application=ApplicationSettings(
                start_monitoring_on_launch=(
                    self.start_monitoring_on_launch.isChecked()
                ),
                start_with_windows=(
                    self.start_with_windows.isChecked()
                ),
                logging_enabled=self.logging_enabled.isChecked(),
            ),
        )

        settings.validate()
        return settings

    def save_settings(self) -> None:
        try:
            settings = self._collect()
            destination = write_settings_file(
                settings,
                get_user_config_path(),
            )

            logger.info(
                "User settings saved: %s",
                destination,
            )

        except Exception as exc:
            logger.exception("Could not save settings.")

            QMessageBox.critical(
                self,
                "Settings error",
                f"Could not save settings:\n\n{exc}",
            )
            return

        # Close first: the tray then offers to restart monitoring.
        self.accept()
        self.settings_saved.emit(str(destination))
