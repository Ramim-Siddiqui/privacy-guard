from __future__ import annotations

import logging
import sys

from PySide6.QtCore import QLockFile, QObject, QTimer, QUrl, Slot
from PySide6.QtGui import QAction, QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QMenu,
    QMessageBox,
    QStyle,
    QSystemTrayIcon,
)

from privacy_guard import __version__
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
from privacy_guard.ui.settings_window import SettingsWindow
from privacy_guard.utils import (
    AutostartError,
    ensure_runtime_directories,
    get_config_path,
    get_icon_path,
    get_user_data_directory,
    install_exception_hooks,
    set_autostart,
    setup_logging,
    shutdown_logging,
)

logger = logging.getLogger(__name__)

APPLICATION_TITLE = "Privacy Guard"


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
        self.tray_icon.setToolTip(f"{APPLICATION_TITLE} — Stopped")
        self.tray_icon.activated.connect(
            self._on_tray_activated
        )

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(500)
        self.poll_timer.timeout.connect(self._refresh_status)

    def _create_actions(self) -> None:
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

        self.settings_action = QAction(
            "Settings",
            self,
        )
        self.settings_action.triggered.connect(
            self.show_settings_window
        )

        self.show_status_action = QAction(
            "Show status",
            self,
        )
        self.show_status_action.triggered.connect(
            self.show_status_dialog
        )

        self.open_data_folder_action = QAction(
            "Open data folder",
            self,
        )
        self.open_data_folder_action.triggered.connect(
            self.open_data_folder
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
        self.tray_menu.addAction(self.open_data_folder_action)

        self.tray_menu.addSeparator()
        self.tray_menu.addAction(self.quit_action)

    def start(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            QMessageBox.critical(
                None,
                APPLICATION_TITLE,
                "The Windows system tray is not available.",
            )
            self.application.quit()
            return

        self.tray_icon.show()
        self.poll_timer.start()

        if self.settings.application.start_monitoring_on_launch:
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
                f"{APPLICATION_TITLE} — Starting"
            )

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(True)

            self.tray_icon.showMessage(
                APPLICATION_TITLE,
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
                APPLICATION_TITLE,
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
            f"{intrusion_status}\n\n"
            f"Version: {__version__}\n"
            f"Settings file: {get_config_path()}"
        )

        if snapshot.last_error:
            message += f"\n\nLast error:\n{snapshot.last_error}"

        QMessageBox.information(
            None,
            "Privacy Guard Status",
            message,
        )

    @Slot()
    def open_data_folder(self) -> None:
        folder = get_user_data_directory()
        ensure_runtime_directories()

        QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(folder))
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

            if snapshot.status == MonitoringStatus.ERROR:
                self.tray_icon.showMessage(
                    "Privacy Guard stopped",
                    (snapshot.last_error or "Monitoring failed.")
                    + "\nChoose Start monitoring to try again.",
                    QSystemTrayIcon.MessageIcon.Critical,
                    8000,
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
                f"{APPLICATION_TITLE} — Monitoring\n"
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
            tooltip = f"{APPLICATION_TITLE} — Starting"
            status_text = "Status: Starting"

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(True)

        elif status == MonitoringStatus.STOPPING:
            icon = self._paused_icon
            tooltip = f"{APPLICATION_TITLE} — Stopping"
            status_text = "Status: Stopping"

            self.start_action.setEnabled(False)
            self.pause_action.setEnabled(False)

        elif status == MonitoringStatus.ERROR:
            icon = self._error_icon
            tooltip = f"{APPLICATION_TITLE} — Error"
            status_text = "Status: Error"

            self.start_action.setEnabled(True)
            self.pause_action.setEnabled(False)

        else:
            icon = self._paused_icon
            tooltip = f"{APPLICATION_TITLE} — Paused"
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

        try:
            new_settings = load_settings()

        except Exception as exc:
            logger.exception("Saved settings could not be loaded.")
            self._show_error(
                "Settings could not be applied.",
                str(exc),
            )
            return

        apply_autostart(new_settings)

        was_running = self.service.is_running

        if was_running:
            answer = QMessageBox.question(
                None,
                "Restart monitoring",
                "Settings were saved. Restart monitoring now to "
                "use them?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )

            if answer != QMessageBox.StandardButton.Yes:
                # The new settings are used the next time monitoring
                # starts.
                self.settings = new_settings
                return

        try:
            self.service.stop(wait=True)

            if self.service.thread is not None and (
                self.service.thread.is_alive()
            ):
                raise RuntimeError(
                    "Monitoring did not stop in time. "
                    "Try again in a few seconds."
                )

            self.settings = new_settings
            self.service = MonitoringService(self.settings)

            if was_running:
                self.service.start()

        except Exception as exc:
            logger.exception(
                "Could not restart monitoring with new settings."
            )
            self._show_error(
                "Could not restart monitoring.",
                str(exc),
            )

        self._refresh_status()

    @Slot(int)
    def _clear_settings_window(
        self,
        result: int,
    ) -> None:
        self.settings_window = None


def apply_autostart(settings: Settings) -> None:
    """Keep the Windows startup entry in step with the settings."""
    try:
        set_autostart(settings.application.start_with_windows)

    except AutostartError:
        logger.exception("Could not update the Windows startup entry.")


def _acquire_single_instance_lock() -> QLockFile | None:
    """
    Return a held lock, or None if Privacy Guard is already running.

    Two copies would compete for the camera.
    """
    ensure_runtime_directories()

    lock = QLockFile(
        str(get_user_data_directory() / "privacy_guard.lock")
    )
    lock.setStaleLockTime(0)

    if not lock.tryLock(100):
        return None

    return lock


def main() -> int:
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName(APPLICATION_TITLE)
    application.setApplicationDisplayName(APPLICATION_TITLE)
    application.setApplicationVersion(__version__)
    application.setQuitOnLastWindowClosed(False)

    try:
        settings = load_settings()

    except Exception as exc:
        # There is no console in the packaged app, so the error has to
        # be shown in a window.
        QMessageBox.critical(
            None,
            APPLICATION_TITLE,
            "Privacy Guard could not load its settings.\n\n"
            f"{exc}\n\n"
            "Fix or delete the settings file and start the app again.",
        )
        return 1

    setup_logging(
        enabled=settings.application.logging_enabled,
        level=logging.INFO,
        console=True,
    )
    install_exception_hooks()

    instance_lock = _acquire_single_instance_lock()

    if instance_lock is None:
        logger.info("Privacy Guard is already running.")
        QMessageBox.information(
            None,
            APPLICATION_TITLE,
            "Privacy Guard is already running. "
            "Look for its icon in the system tray.",
        )
        shutdown_logging()
        return 0

    logger.info(
        "Starting Privacy Guard %s tray application.",
        __version__,
    )

    apply_autostart(settings)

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
        instance_lock.unlock()
        shutdown_logging()


if __name__ == "__main__":
    raise SystemExit(main())
