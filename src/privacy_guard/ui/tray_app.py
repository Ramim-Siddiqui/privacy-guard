from __future__ import annotations
import logging
import sys

from PySide6.QtCore import QObject, QTimer, Slot
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QMenu,
    QMessageBox,
    QStyle,
    QSystemTrayIcon,
)

from privacy_guard.configuration import (
    Settings,
    load_settings,
)

from privacy_guard.monitoring import (
    MonitoringService,
    MonitoringSnapshot,
    MonitoringStatus,
)
from privacy_guard.privacy import PrivacyActionStatus
from privacy_guard.utils import (
    get_icon_path,
    install_exception_hooks,
    setup_logging,
    shutdown_logging,
)
from privacy_guard.ui.settings_window import SettingsWindow
logger = logging.getLogger(__name__)



class PrivacyGuardTrayApp(QObject):
    """
    Windows system-tray controller for Privacy Guard.

    Qt remains in the main thread while MonitoringService performs camera
    processing in its background thread.
    """

    def __init__(
        self,
        application: QApplication,
        settings: Settings,
    ) -> None:
        super().__init__()
        self.settings_window: SettingsWindow | None = None
        self.application = application
        self.application.setQuitOnLastWindowClosed(False)

        self.settings = settings
        self.service = MonitoringService(self.settings)

        self._quitting = False
        self._last_notification_event: tuple[int, float] | None = None
        self._last_status: MonitoringStatus | None = None

        self._active_icon = self._load_icon(
            "tray_active.ico",
            QStyle.StandardPixmap.SP_DialogApplyButton,
        )
        self._paused_icon = self._load_icon(
            "tray_paused.ico",
            QStyle.StandardPixmap.SP_MediaPause,
        )
        self._triggered_icon = self._load_icon(
            "tray_triggered.ico",
            QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        self._error_icon = self._load_icon(
            "tray_triggered.ico",
            QStyle.StandardPixmap.SP_MessageBoxCritical,
        )

        self.tray_icon = QSystemTrayIcon(
            self._paused_icon,
            self.application,
        )

        self.tray_menu = QMenu()
        self._create_actions()
        self._build_menu()

        self.tray_icon.setContextMenu(self.tray_menu)
        self.tray_icon.setToolTip("Privacy Guard — Stopped")
        self.tray_icon.activated.connect(
            self._on_tray_activated
        )

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(500)
        self.poll_timer.timeout.connect(self._refresh_status)

    def _create_actions(self) -> None:
        self.settings_action = QAction(
            "Settings",
            self,
        )
        self.settings_action.triggered.connect(
            self.show_settings_window
        )
        self.status_action = QAction(
            "Status: Stopped",
            self,
        )
        self.status_action.setEnabled(False)

        self.start_action = QAction(
            "Start monitoring",
            self,
        )
        self.start_action.triggered.connect(
            self.start_monitoring
        )

        self.pause_action = QAction(
            "Pause monitoring",
            self,
        )
        self.pause_action.setEnabled(False)
        self.pause_action.triggered.connect(
            self.pause_monitoring
        )

        self.restart_action = QAction(
            "Restart monitoring",
            self,
        )
        self.restart_action.triggered.connect(
            self.restart_monitoring
        )

        self.show_status_action = QAction(
            "Show status",
            self,
        )
        self.show_status_action.triggered.connect(
            self.show_status_dialog
        )

        self.quit_action = QAction(
            "Exit Privacy Guard",
            self,
        )
        self.quit_action.triggered.connect(
            self.quit_application
        )

    def _build_menu(self) -> None:
        self.tray_menu.addAction(self.status_action)
        self.tray_menu.addSeparator()

        self.tray_menu.addAction(self.start_action)
        self.tray_menu.addAction(self.pause_action)
        self.tray_menu.addAction(self.restart_action)
        
        self.tray_menu.addSeparator()
        self.tray_menu.addAction(self.settings_action)
        self.tray_menu.addAction(self.show_status_action)
        
        self.tray_menu.addSeparator()
        self.tray_menu.addAction(self.show_status_action)

        self.tray_menu.addSeparator()
        self.tray_menu.addAction(self.quit_action)

    def start(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            QMessageBox.critical(
                None,
                "Privacy Guard",
                "The Windows system tray is not available.",
            )
            self.application.quit()
            return

        self.tray_icon.show()
        self.poll_timer.start()

        if self.settings.application.start_minimized:
            self.start_monitoring()
        else:
            self._refresh_status()

    @Slot()
    def start_monitoring(self) -> None:
        if self.service.is_running:
            return

        snapshot = self.service.get_snapshot()

        try:
            if snapshot.status in {
                MonitoringStatus.STOPPED,
                MonitoringStatus.ERROR,
            }:
                self.service.reset()

            self.service.start()

            self.tray_icon.setIcon(self._active_icon)
            self.tray_icon.setToolTip(
                "Privacy Guard — Starting"
            )

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(True)

            self.tray_icon.showMessage(
                "Privacy Guard",
                "Camera monitoring is starting.",
                QSystemTrayIcon.MessageIcon.Information,
                2000,
            )

        except Exception as exc:
            logger.exception(
                "Could not start monitoring from the tray."
            )

            self._show_error(
                "Could not start monitoring.",
                str(exc),
            )

    @Slot()
    def pause_monitoring(self) -> None:
        if not self.service.is_running:
            return

        self.pause_action.setEnabled(False)
        self.status_action.setText("Status: Stopping")

        # Stop without blocking the Qt event loop. The polling timer will
        # detect when the service reaches STOPPED.
        self.service.stop(wait=False)

    @Slot()
    def restart_monitoring(self) -> None:
        try:
            if self.service.is_running:
                self.service.stop(wait=True)

            self.service.reset()
            self.service.start()

            self.tray_icon.showMessage(
                "Privacy Guard",
                "Monitoring restarted.",
                QSystemTrayIcon.MessageIcon.Information,
                2000,
            )

        except Exception as exc:
            logger.exception(
                "Could not restart monitoring."
            )

            self._show_error(
                "Could not restart monitoring.",
                str(exc),
            )

    @Slot()
    def show_status_dialog(self) -> None:
        snapshot = self.service.get_snapshot()

        intrusion_status = "Not available"

        if snapshot.latest_intrusion is not None:
            intrusion_status = (
                snapshot.latest_intrusion.status.value
            )

        message = (
            f"Service: {snapshot.status.value}\n"
            f"Visible people: "
            f"{snapshot.visible_person_count}\n"
            f"Primary track: "
            f"{snapshot.primary_track_id or 'Waiting'}\n"
            f"Captured frames: "
            f"{snapshot.captured_frames}\n"
            f"Processed frames: "
            f"{snapshot.processed_frames}\n"
            f"Privacy actions: "
            f"{snapshot.privacy_actions}\n"
            f"Intrusion status: "
            f"{intrusion_status}"
        )

        if snapshot.last_error:
            message += f"\n\nLast error:\n{snapshot.last_error}"

        QMessageBox.information(
            None,
            "Privacy Guard Status",
            message,
        )

    @Slot()
    def quit_application(self) -> None:
        if self._quitting:
            return

        self._quitting = True

        self.poll_timer.stop()
        self.status_action.setText("Status: Exiting")

        try:
            self.service.stop(
                wait=True,
                timeout=5.0,
            )
        except Exception:
            logger.exception(
                "Error while stopping monitoring during exit."
            )

        self.tray_icon.hide()
        self.application.quit()

    @Slot()
    def _refresh_status(self) -> None:
        snapshot = self.service.get_snapshot()

        self._update_tray_appearance(snapshot)
        self._handle_privacy_notification(snapshot)

        if snapshot.status != self._last_status:
            logger.info(
                "Tray observed monitoring status: %s",
                snapshot.status.value,
            )
            self._last_status = snapshot.status

    def _update_tray_appearance(
        self,
        snapshot: MonitoringSnapshot,
    ) -> None:
        status = snapshot.status

        if status == MonitoringStatus.RUNNING:
            intrusion = snapshot.latest_intrusion

            if (
                intrusion is not None
                and intrusion.should_trigger
            ):
                icon = self._triggered_icon
            else:
                icon = self._active_icon

            tooltip = (
                "Privacy Guard — Monitoring\n"
                f"People: {snapshot.visible_person_count}\n"
                f"Primary: "
                f"{snapshot.primary_track_id or 'Waiting'}"
            )

            status_text = (
                "Status: Monitoring "
                f"({snapshot.visible_person_count} visible)"
            )

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(True)

        elif status == MonitoringStatus.STARTING:
            icon = self._active_icon
            tooltip = "Privacy Guard — Starting"
            status_text = "Status: Starting"

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(True)

        elif status == MonitoringStatus.STOPPING:
            icon = self._paused_icon
            tooltip = "Privacy Guard — Stopping"
            status_text = "Status: Stopping"

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(False)

        elif status == MonitoringStatus.ERROR:
            icon = self._error_icon
            tooltip = "Privacy Guard — Error"
            status_text = "Status: Error"

            self.start_action.setEnabled(True)
            self.pause_action.setEnabled(False)

        else:
            icon = self._paused_icon
            tooltip = "Privacy Guard — Paused"
            status_text = "Status: Paused"

            self.start_action.setEnabled(True)
            self.pause_action.setEnabled(False)

        self.tray_icon.setIcon(icon)
        self.tray_icon.setToolTip(tooltip)
        self.status_action.setText(status_text)

    def _handle_privacy_notification(
        self,
        snapshot: MonitoringSnapshot,
    ) -> None:
        action = snapshot.latest_privacy_action

        if action is None:
            return

        event = action.intrusion_event

        if event is None:
            return

        event_key = (
            event.track_id,
            event.triggered_at,
        )

        if event_key == self._last_notification_event:
            return

        self._last_notification_event = event_key

        if action.status == PrivacyActionStatus.EXECUTED:
            self.tray_icon.setIcon(self._triggered_icon)

            self.tray_icon.showMessage(
                "Privacy mode activated",
                "Another person was detected. "
                "Application windows were minimized.",
                QSystemTrayIcon.MessageIcon.Warning,
                3000,
            )

            QTimer.singleShot(
                3000,
                self._refresh_status,
            )

        elif action.status == PrivacyActionStatus.FAILED:
            self.tray_icon.showMessage(
                "Privacy action failed",
                action.error or action.message,
                QSystemTrayIcon.MessageIcon.Critical,
                5000,
            )

    @Slot(QSystemTrayIcon.ActivationReason)
    def _on_tray_activated(
        self,
        reason: QSystemTrayIcon.ActivationReason,
    ) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.show_status_dialog()

    def _load_icon(
        self,
        filename: str,
        fallback: QStyle.StandardPixmap,
    ) -> QIcon:
        icon_path = get_icon_path(filename)

        if icon_path.is_file():
            icon = QIcon(str(icon_path))

            if not icon.isNull():
                return icon

        logger.warning(
            "Tray icon was not found or could not be loaded: %s",
            icon_path,
        )

        return self.application.style().standardIcon(fallback)

    @staticmethod
    def _show_error(
        title: str,
        details: str,
    ) -> None:
        QMessageBox.critical(
            None,
            title,
            details,
        )
    @Slot()
    def show_settings_window(self) -> None:
        if (
            self.settings_window is not None
            and self.settings_window.isVisible()
        ):
            self.settings_window.raise_()
            self.settings_window.activateWindow()
            return

        self.settings_window = SettingsWindow()
        self.settings_window.settings_saved.connect(
            self._on_settings_saved
        )
        self.settings_window.finished.connect(
            self._clear_settings_window
        )

        self.settings_window.show()
        self.settings_window.raise_()
        self.settings_window.activateWindow()

    @Slot(str)
    def _on_settings_saved(
        self,
        config_path: str,
    ) -> None:
        logger.info(
            "Settings updated through tray interface: %s",
            config_path,
        )

        answer = QMessageBox.question(
            None,
            "Restart monitoring",
            "Settings were saved. Restart monitoring now?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )

        if answer == QMessageBox.StandardButton.Yes:
            self.settings = load_settings()
            self.service.stop(wait=True)
            self.service = MonitoringService(self.settings)
            self.service.start()

    @Slot(int)
    def _clear_settings_window(
        self,
        result: int,
    ) -> None:
        self.settings_window = None



def main() -> int:
    settings = load_settings()

    setup_logging(
        enabled=settings.application.logging_enabled,
        level=logging.INFO,
        console=True,
    )
    install_exception_hooks()

    logger.info("Starting Privacy Guard tray application.")

    application = QApplication(sys.argv)
    application.setApplicationName("Privacy Guard")
    application.setApplicationDisplayName("Privacy Guard")
    application.setQuitOnLastWindowClosed(False)

    tray_app = PrivacyGuardTrayApp(
        application=application,
        settings=settings,
    )
    tray_app.start()

    try:
        return application.exec()

    finally:
        logger.info(
            "Privacy Guard tray application exited."
        )
        shutdown_logging()


if __name__ == "__main__":
    raise SystemExit(main())