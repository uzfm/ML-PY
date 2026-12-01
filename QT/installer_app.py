from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets


def get_runtime_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


RUNTIME_DIR = get_runtime_dir()
# During development builds PyInstaller places the standalone installer in
# QT\dist while the application package is in QT\dist\ML_MicrOptik. When the
# installer is copied into that package, both files are already side by side.
# Support both layouts so the top-level build artifact cannot fail with a
# misleading "application executable was not found" message.
PACKAGE_DIR = RUNTIME_DIR / "ML_MicrOptik"
APP_DIR = PACKAGE_DIR if not (RUNTIME_DIR / "ML_MicrOptik.exe").exists() and (PACKAGE_DIR / "ML_MicrOptik.exe").exists() else RUNTIME_DIR
INSTALL_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs" / "ML MicrOptik"
DESKTOP_DIR = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
START_MENU_DIR = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "ML MicrOptik"
APP_ICON = APP_DIR / "AI.ico"


class InstallationCancelled(Exception):
    """Користувач скасував поточну операцію."""


class InstallerSignals(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, str)
    log = QtCore.pyqtSignal(str)
    completed = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()


class InstallerWindow(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ML MicrOptik Installer")
        self.setWindowIcon(QtGui.QIcon(str(APP_ICON if APP_ICON.exists() else "")))
        self.resize(720, 520)
        self.setMinimumSize(620, 440)
        self.operation_running = False
        self.cancel_requested = threading.Event()
        self.signals = InstallerSignals()
        self.signals.progress.connect(self._set_progress)
        self.signals.log.connect(self._append_log)
        self.signals.completed.connect(self._operation_completed)
        self.signals.failed.connect(self._operation_failed)
        self.signals.cancelled.connect(self._operation_cancelled)
        self.setStyleSheet(
            "QWidget{background:#f5f7fb;font-family:'Segoe UI';}"
            "QLabel{color:#1f2937;}"
            "QPushButton{background:#2563eb;color:white;border-radius:6px;padding:8px 12px;}"
            "QPushButton:hover{background:#1d4ed8;}"
            "QProgressBar{border:1px solid #cbd5e1;border-radius:6px;text-align:center;}"
            "QProgressBar::chunk{background-color:#2563eb;border-radius:6px;}"
            "QPlainTextEdit{background:#111827;color:#d1fae5;border:1px solid #374151;"
            "border-radius:6px;font-family:Consolas;font-size:10pt;padding:6px;}"
        )

        layout = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("ML MicrOptik Installer")
        title.setStyleSheet("font-size:20px;font-weight:bold;")
        subtitle = QtWidgets.QLabel("Choose an action for ML MicrOptik:")
        subtitle.setStyleSheet("font-size:11px;margin-bottom:8px;")

        buttons = QtWidgets.QHBoxLayout()
        self.install_button = QtWidgets.QPushButton("Install / Update")
        self.install_button.clicked.connect(self.on_install)
        self.uninstall_button = QtWidgets.QPushButton("Uninstall")
        self.uninstall_button.clicked.connect(self.on_uninstall)
        buttons.addWidget(self.install_button)
        buttons.addWidget(self.uninstall_button)

        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.on_cancel_or_ok)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        self.progress.setRange(0, 100)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        terminal_label = QtWidgets.QLabel("Installation log")
        terminal_label.setStyleSheet("font-weight:bold;margin-top:6px;")
        self.terminal = QtWidgets.QPlainTextEdit()
        self.terminal.setReadOnly(True)
        self.terminal.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.terminal.document().setMaximumBlockCount(5000)

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addLayout(buttons)
        layout.addWidget(self.cancel_button)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(terminal_label)
        layout.addWidget(self.terminal, 1)

    def set_busy(self, enabled: bool, text: str = "") -> None:
        self.operation_running = enabled
        self.install_button.setEnabled(not enabled)
        self.uninstall_button.setEnabled(not enabled)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("Cancel" if enabled else "OK")
        self.progress.setVisible(enabled)
        self.status.setText(text)

    def on_cancel_or_ok(self) -> None:
        if not self.operation_running:
            self.close()
            return
        self.cancel_requested.set()
        self.cancel_button.setEnabled(False)
        self.status.setText("Cancelling, please wait...")
        self._append_log("CANCEL REQUESTED: waiting for the current file operation to stop.")

    def on_install(self) -> None:
        self.cancel_requested.clear()
        self.terminal.clear()
        self.progress.setValue(0)
        self.set_busy(True, "Installing ML MicrOptik...")
        self._append_log(f"Source: {APP_DIR}")
        self._append_log(f"Destination: {INSTALL_DIR}")
        threading.Thread(target=self._install_worker, daemon=True).start()

    def on_uninstall(self) -> None:
        self.cancel_requested.clear()
        self.terminal.clear()
        self.progress.setValue(0)
        self.set_busy(True, "Removing ML MicrOptik...")
        self._append_log(f"Removing: {INSTALL_DIR}")
        threading.Thread(target=self._uninstall_worker, daemon=True).start()

    def _install_worker(self) -> None:
        try:
            self._do_install()
        except InstallationCancelled:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))

    def _uninstall_worker(self) -> None:
        try:
            self._do_uninstall()
        except InstallationCancelled:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))

    def _do_install(self) -> None:
        self._update_progress(2, "Checking installation package...")
        self._log("Checking installation package...")
        if not (APP_DIR / "ML_MicrOptik.exe").exists():
            raise FileNotFoundError("The application executable was not found in this package.")

        self._check_cancelled()
        self._update_progress(5, "Preparing install folder...")
        INSTALL_DIR.mkdir(parents=True, exist_ok=True)

        files = self._collect_install_files()
        total_bytes = max(sum(source.stat().st_size for source, _ in files), 1)
        copied_bytes = 0
        self._log(f"Files to copy: {len(files)} ({total_bytes / (1024 * 1024):.1f} MB)")
        for source, relative_path in files:
            self._check_cancelled()
            self._log(f"Copying: {relative_path}")
            copied_bytes = self._copy_file_with_progress(
                source, target=INSTALL_DIR / relative_path,
                copied_bytes=copied_bytes, total_bytes=total_bytes
            )

        self._check_cancelled()
        self._update_progress(91, "Creating uninstaller...")
        self._log("Creating uninstaller...")
        self._write_uninstall_script()
        self._check_cancelled()
        self._update_progress(94, "Creating shortcuts...")
        self._log("Creating shortcuts...")
        self._create_shortcuts_for_app()
        self._update_progress(100, "Installation completed.")
        self._log("SUCCESS: Installation completed. The app is ready to use.")
        self.signals.completed.emit("Installation completed. The app is ready to use.")

    def _do_uninstall(self) -> None:
        self._update_progress(10, "Preparing uninstall...")
        self._log("Preparing uninstall...")
        self._check_cancelled()
        if INSTALL_DIR.exists():
            self._update_progress(30, "Removing installed files...")
            self._log(f"Removing folder: {INSTALL_DIR}")
            shutil.rmtree(INSTALL_DIR, ignore_errors=True)
        self._check_cancelled()
        shortcuts = [
            DESKTOP_DIR / "ML MicrOptik.lnk",
            DESKTOP_DIR / "ML MicrOptik Installer.lnk",
            DESKTOP_DIR / "ML MicrOptik Setup.lnk",
            DESKTOP_DIR / "Uninstall ML MicrOptik.lnk",
            START_MENU_DIR / "ML MicrOptik.lnk",
            START_MENU_DIR / "ML MicrOptik Installer.lnk",
            START_MENU_DIR / "ML MicrOptik Setup.lnk",
            START_MENU_DIR / "Uninstall ML MicrOptik.lnk",
        ]
        self._update_progress(80, "Removing shortcuts...")
        for path in shortcuts:
            self._check_cancelled()
            if path.exists():
                self._log(f"Removing shortcut: {path}")
                path.unlink()
        if START_MENU_DIR.exists():
            shutil.rmtree(START_MENU_DIR, ignore_errors=True)
        self._update_progress(100, "Uninstall completed.")
        self._log("SUCCESS: Uninstall completed.")
        self.signals.completed.emit("Uninstall completed.")

    def _collect_install_files(self) -> list[tuple[Path, Path]]:
        excluded = {
            "ml_microptik_installer.exe.manifest",
            "ml_microptik_installer.pkg",
            "ml_microptik_setup.exe.manifest",
            "ml_microptik_setup.pkg",
        }
        files = [
            (source, source.relative_to(APP_DIR))
            for source in APP_DIR.rglob("*")
            if source.is_file() and source.name.lower() not in excluded
        ]
        files.sort(key=lambda item: str(item[1]).lower())
        return files

    def _copy_file_with_progress(
        self, source: Path, target: Path, copied_bytes: int, total_bytes: int
    ) -> int:
        if source.resolve() == target.resolve():
            copied_bytes += source.stat().st_size
            value = min(90, 5 + int((copied_bytes / total_bytes) * 85))
            self._update_progress(value, f"Already installed: {source.name}")
            return copied_bytes
        target.parent.mkdir(parents=True, exist_ok=True)
        relative_path = source.relative_to(APP_DIR)
        with source.open("rb") as input_file, target.open("wb") as output_file:
            while True:
                self._check_cancelled()
                chunk = input_file.read(4 * 1024 * 1024)
                if not chunk:
                    break
                output_file.write(chunk)
                copied_bytes += len(chunk)
                value = min(90, 5 + int((copied_bytes / total_bytes) * 85))
                self._update_progress(value, f"Copying {relative_path}...")
        shutil.copystat(source, target)
        return copied_bytes

    def _check_cancelled(self) -> None:
        if self.cancel_requested.is_set():
            raise InstallationCancelled()

    def _log(self, text: str) -> None:
        self.signals.log.emit(text)

    def _update_progress(self, value: int, text: str) -> None:
        self.signals.progress.emit(value, text)

    @QtCore.pyqtSlot(int, str)
    def _set_progress(self, value: int, text: str) -> None:
        self.progress.setVisible(True)
        self.progress.setValue(value)
        self.status.setText(text)

    @QtCore.pyqtSlot(str)
    def _append_log(self, text: str) -> None:
        self.terminal.appendPlainText(text)
        scrollbar = self.terminal.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    @QtCore.pyqtSlot(str)
    def _operation_completed(self, message: str) -> None:
        self.operation_running = False
        self.install_button.setEnabled(False)
        self.uninstall_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("OK")
        self.progress.setVisible(True)
        self.progress.setValue(100)
        self.status.setText(message)

    @QtCore.pyqtSlot(str)
    def _operation_failed(self, message: str) -> None:
        self.operation_running = False
        self._append_log(f"ERROR: {message}")
        self.install_button.setEnabled(True)
        self.uninstall_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("OK")
        self.progress.setVisible(True)
        self.status.setText(f"Installation failed: {message}")

    @QtCore.pyqtSlot()
    def _operation_cancelled(self) -> None:
        self.operation_running = False
        self._append_log("CANCELLED: Operation stopped by the user.")
        self.install_button.setEnabled(True)
        self.uninstall_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("OK")
        self.progress.setVisible(True)
        self.status.setText("Operation cancelled.")

    def _write_uninstall_script(self) -> None:
        uninstall_script = INSTALL_DIR / "UNINSTALL_ML_MICROPTIK.cmd"
        uninstall_script.write_text(
            "@echo off\n"
            "setlocal\n"
            "set \"INSTALL_DIR=%LOCALAPPDATA%\\Programs\\ML MicrOptik\"\n"
            "set \"DESKTOP=%USERPROFILE%\\Desktop\"\n"
            "set \"START_MENU=%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\ML MicrOptik\"\n"
            "if exist \"%INSTALL_DIR%\" rmdir /s /q \"%INSTALL_DIR%\"\n"
            "if exist \"%DESKTOP%\\ML MicrOptik.lnk\" del /f /q \"%DESKTOP%\\ML MicrOptik.lnk\"\n"
            "if exist \"%DESKTOP%\\ML MicrOptik Installer.lnk\" del /f /q \"%DESKTOP%\\ML MicrOptik Installer.lnk\"\n"
            "if exist \"%DESKTOP%\\ML MicrOptik Setup.lnk\" del /f /q \"%DESKTOP%\\ML MicrOptik Setup.lnk\"\n"
            "if exist \"%DESKTOP%\\Uninstall ML MicrOptik.lnk\" del /f /q \"%DESKTOP%\\Uninstall ML MicrOptik.lnk\"\n"
            "if exist \"%START_MENU%\\ML MicrOptik.lnk\" del /f /q \"%START_MENU%\\ML MicrOptik.lnk\"\n"
            "if exist \"%START_MENU%\\ML MicrOptik Installer.lnk\" del /f /q \"%START_MENU%\\ML MicrOptik Installer.lnk\"\n"
            "if exist \"%START_MENU%\\ML MicrOptik Setup.lnk\" del /f /q \"%START_MENU%\\ML MicrOptik Setup.lnk\"\n"
            "if exist \"%START_MENU%\\Uninstall ML MicrOptik.lnk\" del /f /q \"%START_MENU%\\Uninstall ML MicrOptik.lnk\"\n"
            "if exist \"%START_MENU%\" rmdir /s /q \"%START_MENU%\"\n"
            "echo Uninstalled.\n"
            "pause\n",
            encoding="utf-8",
        )

    def _create_shortcuts_for_app(self) -> None:
        app_exe = INSTALL_DIR / "ML_MicrOptik.exe"
        installer_exe = INSTALL_DIR / "ML_MicrOptik_Installer.exe"
        if not app_exe.exists():
            app_exe = APP_DIR / "ML_MicrOptik.exe"
        if not installer_exe.exists():
            installer_exe = APP_DIR / "ML_MicrOptik_Installer.exe"
        for obsolete in (
            DESKTOP_DIR / "ML MicrOptik Installer.lnk",
            DESKTOP_DIR / "ML MicrOptik Setup.lnk",
            DESKTOP_DIR / "Uninstall ML MicrOptik.lnk",
            START_MENU_DIR / "ML MicrOptik Setup.lnk",
            START_MENU_DIR / "Uninstall ML MicrOptik.lnk",
        ):
            obsolete.unlink(missing_ok=True)
        self._create_shortcut(DESKTOP_DIR / "ML MicrOptik.lnk", app_exe, "ML MicrOptik", app_exe)
        START_MENU_DIR.mkdir(parents=True, exist_ok=True)
        self._create_shortcut(START_MENU_DIR / "ML MicrOptik.lnk", app_exe, "ML MicrOptik", app_exe)
        self._create_shortcut(START_MENU_DIR / "ML MicrOptik Installer.lnk", installer_exe, "ML MicrOptik Installer", app_exe)

    def _create_shortcut(self, path: Path, target: Path, description: str, icon_path: Path) -> None:
        self._check_cancelled()
        path.parent.mkdir(parents=True, exist_ok=True)
        command = "; ".join([
            "$shell = New-Object -ComObject WScript.Shell",
            f"$shortcut = $shell.CreateShortcut({self._ps_quote(path)})",
            f"$shortcut.TargetPath = {self._ps_quote(target)}",
            f"$shortcut.WorkingDirectory = {self._ps_quote(target.parent)}",
            f"$shortcut.IconLocation = {self._ps_quote(str(icon_path) + ',0')}",
            f"$shortcut.Description = {self._ps_quote(description)}",
            "$shortcut.Save()",
        ])
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
            check=False,
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.stdout.strip():
            self._log(result.stdout.strip())
        if result.stderr.strip():
            self._log(result.stderr.strip())
        if result.returncode != 0:
            raise RuntimeError(f"Could not create shortcut: {path}")
        self._log(f"Shortcut created: {path}")

    def _ps_quote(self, value: Path | str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.operation_running:
            self.cancel_requested.set()
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling, please wait...")
            self._append_log(
                "CANCEL REQUESTED: the installer will close after the current operation stops."
            )
            event.ignore()
            return
        event.accept()


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    window = InstallerWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
