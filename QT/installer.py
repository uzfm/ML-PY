from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


QT_DIR = Path(__file__).resolve().parent
ROOT = QT_DIR.parent
ENTRY = QT_DIR / "main.py"
HELP_CONTENT = QT_DIR / "help_content.py"
ICON = ROOT / "AI.ico"
APP_NAME = "ML_MicrOptik"
DIST_ROOT = QT_DIR / "dist"
BUILD_ROOT = QT_DIR / "build"
APP_DIR = DIST_ROOT / APP_NAME
EXE = APP_DIR / f"{APP_NAME}.exe"
INSTALLER_APP = QT_DIR / "installer_app.py"
SETUP_EXE = DIST_ROOT / "ML_MicrOptik_Installer.exe"
PACKAGED_SETUP_EXE = APP_DIR / "ML_MicrOptik_Installer.exe"
APP_DATA = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
LOCAL_APPDATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
DESKTOP_DIR = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
START_MENU_DIR = APP_DATA / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "ML MicrOptik"
INSTALL_ROOT = LOCAL_APPDATA / "Programs" / "ML MicrOptik"
UNINSTALL_SCRIPT = APP_DIR / "UNINSTALL_ML_MICROPTIK.cmd"
SETUP_SCRIPT = APP_DIR / "ML_MicrOptik_Installer.ps1"
SETUP_CMD = APP_DIR / "ML_MicrOptik_Installer.cmd"


def fail(message: str) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(1)


def run(command: list[str]) -> None:
    print("Running:", " ".join(command))
    result = subprocess.run(command, cwd=str(ROOT), text=True)
    if result.returncode:
        fail(f"Command failed with exit code {result.returncode}")


def ensure_files() -> None:
    for path in (
        ENTRY,
        HELP_CONTENT,
        ICON,
        QT_DIR / "backend.py",
        QT_DIR / "train_model.py",
        QT_DIR / "settings.json",
    ):
        if not path.exists():
            fail(f"Required file not found: {path}")
    run([sys.executable, "-m", "PyInstaller", "--version"])


def build_exe() -> None:
    spec = QT_DIR / f"{APP_NAME}.spec"
    if spec.exists():
        spec.unlink()

    run([sys.executable, "-m", "py_compile", str(ENTRY)])
    run([
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", APP_NAME,
        "--icon", str(ICON),
        "--distpath", str(DIST_ROOT),
        "--workpath", str(BUILD_ROOT),
        "--specpath", str(QT_DIR),
        "--paths", str(ROOT),
        "--paths", str(QT_DIR),
        "--hidden-import", "TenserflowML",
        "--hidden-import", "backend",
        "--hidden-import", "train_model",
        "--hidden-import", "help_content",
        "--hidden-import", "tensorflow",
        "--hidden-import", "keras",
        "--hidden-import", "sklearn",
        "--hidden-import", "PIL",
        "--hidden-import", "matplotlib.backends.backend_qtagg",
        "--collect-all", "qdarktheme",
        "--collect-all", "tensorflow",
        "--exclude-module", "PySide6",
        str(ENTRY),
    ])
    if not EXE.exists():
        fail(f"Build completed but EXE was not created: {EXE}")


def build_installer_exe() -> None:
    run([
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onefile", "--windowed",
        "--name", "ML_MicrOptik_Installer",
        "--icon", str(ICON),
        "--distpath", str(DIST_ROOT),
        "--workpath", str(BUILD_ROOT),
        "--specpath", str(QT_DIR),
        str(INSTALLER_APP),
    ])
    if not SETUP_EXE.exists():
        fail(f"Installer EXE was not created: {SETUP_EXE}")
    # The setup executable installs the complete onedir package located beside
    # it. Keep a copy inside that package so it can find ML_MicrOptik.exe and
    # can also be copied to the installed application directory.
    shutil.copy2(SETUP_EXE, PACKAGED_SETUP_EXE)
    print(f"OK: installer added to application package: {PACKAGED_SETUP_EXE}")


def copy_runtime_files() -> None:
    shutil.copy2(ICON, APP_DIR / ICON.name)
    shutil.copy2(QT_DIR / "settings.json", APP_DIR / "settings.json")

    # These files are useful beside the build for diagnostics and for modules
    # that are loaded dynamically by the training backend.
    for name in (
        "TenserflowML.py", "embedding_analyzer.py", "konvertToOnix.py",
        "Predict.py", "README.md",
    ):
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, APP_DIR / name)

    for source in (
        ROOT / "TRAINING_MANUAL.html",
        QT_DIR / "ANALYSIS_GUIDE_UA.html",
        QT_DIR / "AUTOMATIC_SELF_TRAINING_GUIDE.html",
    ):
        if source.exists():
            shutil.copy2(source, APP_DIR / source.name)
    image_source = QT_DIR / "docs" / "images"
    image_target = APP_DIR / "docs" / "images"
    if image_source.exists():
        image_target.mkdir(parents=True, exist_ok=True)
        for source in image_source.glob("*.png"):
            shutil.copy2(source, image_target / source.name)


def refresh_visual_cpp_runtime() -> None:
    """Avoid crashes caused by the old VC runtime shipped inside PyQt6 6.7."""
    system_dir = Path("C:/Windows/System32")
    targets = [APP_DIR / "_internal", APP_DIR / "_internal" / "PyQt6" / "Qt6" / "bin"]
    runtime_names = (
        "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
        "vcruntime140.dll", "vcruntime140_1.dll",
    )
    for name in runtime_names:
        source = system_dir / name
        if not source.exists():
            continue
        for target_dir in targets:
            if target_dir.exists():
                shutil.copy2(source, target_dir / name)
    print("OK: current Microsoft Visual C++ runtime copied into the application package.")


def create_offline_install_script() -> None:
    script = r'''@echo off
setlocal
title ML MicrOptik Installer
set "SOURCE=%~dp0"
set "INSTALL_DIR=%LOCALAPPDATA%\Programs\ML MicrOptik"

echo Installing ML MicrOptik...
if not exist "%SOURCE%ML_MicrOptik.exe" (
  echo ERROR: ML_MicrOptik.exe is missing next to this installer.
  pause
  exit /b 1
)

if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"
robocopy "%SOURCE%." "%INSTALL_DIR%" /E /R:2 /W:1 /XD build dist /XF INSTALL_ON_THIS_PC.cmd
if errorlevel 8 (
  echo ERROR: Failed to copy application files.
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "$shell=New-Object -ComObject WScript.Shell; $desktop=[Environment]::GetFolderPath('Desktop'); $menu=Join-Path ([Environment]::GetFolderPath('Programs')) 'ML MicrOptik'; New-Item -ItemType Directory -Force -Path $menu -ErrorAction SilentlyContinue | Out-Null; $installer=Join-Path $env:LOCALAPPDATA 'Programs\ML MicrOptik\ML_MicrOptik_Installer.cmd'; $exe=Join-Path $env:LOCALAPPDATA 'Programs\ML MicrOptik\ML_MicrOptik.exe'; $work=Split-Path $exe; foreach($old in @((Join-Path $desktop 'ML MicrOptik Setup.lnk'),(Join-Path $desktop 'Uninstall ML MicrOptik.lnk'),(Join-Path $menu 'ML MicrOptik Setup.lnk'),(Join-Path $menu 'Uninstall ML MicrOptik.lnk'))){if(Test-Path $old){Remove-Item $old -Force}}; foreach($item in @(@{Path=(Join-Path $desktop 'ML MicrOptik Installer.lnk'); Target=$installer; Description='ML MicrOptik Installer'}, @{Path=(Join-Path $desktop 'ML MicrOptik.lnk'); Target=$exe; Description='ML MicrOptik'}, @{Path=(Join-Path $menu 'ML MicrOptik Installer.lnk'); Target=$installer; Description='ML MicrOptik Installer'}, @{Path=(Join-Path $menu 'ML MicrOptik.lnk'); Target=$exe; Description='ML MicrOptik'})){ $s=$shell.CreateShortcut($item.Path); $s.TargetPath=$item.Target; $s.WorkingDirectory=$work; $s.IconLocation=$exe+',0'; $s.Description=$item.Description; $s.Save() }"
if errorlevel 1 (
  echo ERROR: Failed to create shortcuts.
  pause
  exit /b 1
)

echo.
echo Installation completed. Python is not required on this computer.
echo Use the 'ML MicrOptik Installer' shortcut to install, update or remove the app.
start "" "%INSTALL_DIR%\ML_MicrOptik_Installer.cmd"
pause
exit /b 0
'''
    script = script.replace("\r\n", "\n").replace("\n", "\r\n")
    (APP_DIR / "INSTALL_ON_THIS_PC.cmd").write_text(script, encoding="utf-8-sig")
    print(f"OK: offline installer created: {APP_DIR / 'INSTALL_ON_THIS_PC.cmd'}")


def create_uninstall_script() -> None:
    script = r'''@echo off
setlocal
title ML MicrOptik Uninstaller
set "INSTALL_DIR=%LOCALAPPDATA%\Programs\ML MicrOptik"
set "DESKTOP=%USERPROFILE%\Desktop"
set "START_MENU=%APPDATA%\Microsoft\Windows\Start Menu\Programs\ML MicrOptik"

echo Removing ML MicrOptik...
if exist "%INSTALL_DIR%" rmdir /s /q "%INSTALL_DIR%"
if exist "%DESKTOP%\ML MicrOptik.lnk" del /f /q "%DESKTOP%\ML MicrOptik.lnk"
if exist "%DESKTOP%\ML MicrOptik Installer.lnk" del /f /q "%DESKTOP%\ML MicrOptik Installer.lnk"
if exist "%DESKTOP%\Uninstall ML MicrOptik.lnk" del /f /q "%DESKTOP%\Uninstall ML MicrOptik.lnk"
if exist "%START_MENU%\ML MicrOptik.lnk" del /f /q "%START_MENU%\ML MicrOptik.lnk"
if exist "%START_MENU%\ML MicrOptik Installer.lnk" del /f /q "%START_MENU%\ML MicrOptik Installer.lnk"
if exist "%START_MENU%\Uninstall ML MicrOptik.lnk" del /f /q "%START_MENU%\Uninstall ML MicrOptik.lnk"
if exist "%START_MENU%" rmdir /s /q "%START_MENU%"

echo Uninstallation completed.
pause
exit /b 0
'''
    script = script.replace("\r\n", "\n").replace("\n", "\r\n")
    UNINSTALL_SCRIPT.write_text(script, encoding="utf-8-sig")
    print(f"OK: uninstall script created: {UNINSTALL_SCRIPT}")


def resolve_windows_paths() -> dict[str, Path]:
    appdata = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
    local_appdata = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    desktop_dir = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    start_menu_dir = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "ML MicrOptik"
    install_dir = local_appdata / "Programs" / "ML MicrOptik"
    return {
        "appdata": appdata,
        "local_appdata": local_appdata,
        "desktop_dir": desktop_dir,
        "start_menu_dir": start_menu_dir,
        "install_dir": install_dir,
    }


def create_setup_launcher_files() -> None:
    setup_ps1 = r'''$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()

$sourceDir = '__SOURCE_DIR__'
$installDir = '__INSTALL_DIR__'
$desktopDir = '__DESKTOP_DIR__'
$startMenuDir = '__START_MENU_DIR__'
$appExe = '__APP_EXE__'
$uninstallScript = '__UNINSTALL_SCRIPT__'
$setupScript = '__SETUP_SCRIPT__'
$setupCmd = '__SETUP_CMD__'

function Ensure-Directory([string]$Path) {
    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
}

function New-Shortcut([string]$Path, [string]$Target, [string]$Description, [string]$IconPath) {
    Ensure-Directory (Split-Path $Path -Parent)
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($Path)
    $shortcut.TargetPath = $Target
    $shortcut.WorkingDirectory = Split-Path $Target -Parent
    $shortcut.IconLocation = "$IconPath,0"
    $shortcut.Description = $Description
    $shortcut.Save()
}

function Install-OrUpdate {
    Ensure-Directory $installDir
    Copy-Item -Path (Join-Path $sourceDir '*') -Destination $installDir -Recurse -Force
    New-Shortcut (Join-Path $desktopDir 'ML MicrOptik.lnk') (Join-Path $installDir 'ML_MicrOptik.exe') 'ML MicrOptik' $appExe
    Ensure-Directory $startMenuDir
    New-Shortcut (Join-Path $startMenuDir 'ML MicrOptik.lnk') (Join-Path $installDir 'ML_MicrOptik.exe') 'ML MicrOptik' $appExe
    foreach ($oldPath in @((Join-Path $desktopDir 'ML MicrOptik Setup.lnk'), (Join-Path $desktopDir 'Uninstall ML MicrOptik.lnk'), (Join-Path $startMenuDir 'ML MicrOptik Setup.lnk'), (Join-Path $startMenuDir 'Uninstall ML MicrOptik.lnk'))) {
        if (Test-Path $oldPath) { Remove-Item $oldPath -Force }
    }
    New-Shortcut (Join-Path $desktopDir 'ML MicrOptik Installer.lnk') $setupCmd 'ML MicrOptik Installer' $appExe
    New-Shortcut (Join-Path $startMenuDir 'ML MicrOptik Installer.lnk') $setupCmd 'ML MicrOptik Installer' $appExe
    [System.Windows.Forms.MessageBox]::Show('Installation completed. The app is ready to use.', 'ML MicrOptik Installer', [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Information) | Out-Null
}

function Remove-App {
    if (Test-Path $installDir) {
        Remove-Item $installDir -Recurse -Force
    }
    $paths = @(
        (Join-Path $desktopDir 'ML MicrOptik.lnk'),
        (Join-Path $desktopDir 'ML MicrOptik Installer.lnk'),
        (Join-Path $desktopDir 'ML MicrOptik Setup.lnk'),
        (Join-Path $desktopDir 'Uninstall ML MicrOptik.lnk'),
        (Join-Path $startMenuDir 'ML MicrOptik.lnk'),
        (Join-Path $startMenuDir 'ML MicrOptik Installer.lnk'),
        (Join-Path $startMenuDir 'ML MicrOptik Setup.lnk'),
        (Join-Path $startMenuDir 'Uninstall ML MicrOptik.lnk')
    )
    foreach ($path in $paths) {
        if (Test-Path $path) {
            Remove-Item $path -Force
        }
    }
    if (Test-Path $startMenuDir) {
        Remove-Item $startMenuDir -Recurse -Force
    }
    [System.Windows.Forms.MessageBox]::Show('Uninstall completed.', 'ML MicrOptik Installer', [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Information) | Out-Null
}

$form = New-Object System.Windows.Forms.Form
$form.Text = 'ML MicrOptik Installer'
$form.Size = New-Object System.Drawing.Size(360, 180)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.MinimizeBox = $false

$label = New-Object System.Windows.Forms.Label
$label.Text = 'Choose an action for ML MicrOptik:'
$label.Location = New-Object System.Drawing.Point(20, 20)
$label.Size = New-Object System.Drawing.Size(300, 24)
$form.Controls.Add($label)

$installButton = New-Object System.Windows.Forms.Button
$installButton.Text = 'Install / Update'
$installButton.Location = New-Object System.Drawing.Point(20, 55)
$installButton.Size = New-Object System.Drawing.Size(140, 32)
$installButton.Add_Click({ Install-OrUpdate; $form.Close() })
$form.Controls.Add($installButton)

$removeButton = New-Object System.Windows.Forms.Button
$removeButton.Text = 'Uninstall'
$removeButton.Location = New-Object System.Drawing.Point(180, 55)
$removeButton.Size = New-Object System.Drawing.Size(140, 32)
$removeButton.Add_Click({ Remove-App; $form.Close() })
$form.Controls.Add($removeButton)

$cancelButton = New-Object System.Windows.Forms.Button
$cancelButton.Text = 'Cancel'
$cancelButton.Location = New-Object System.Drawing.Point(20, 100)
$cancelButton.Size = New-Object System.Drawing.Size(300, 32)
$cancelButton.Add_Click({ $form.Close() })
$form.Controls.Add($cancelButton)

[void]$form.ShowDialog()
'''
    replacements = {
        '__SOURCE_DIR__': str(APP_DIR.resolve()),
        '__INSTALL_DIR__': str(INSTALL_ROOT.resolve()),
        '__DESKTOP_DIR__': str(DESKTOP_DIR.resolve()),
        '__START_MENU_DIR__': str(START_MENU_DIR.resolve()),
        '__APP_EXE__': str(EXE.resolve()),
        '__UNINSTALL_SCRIPT__': str(UNINSTALL_SCRIPT.resolve()),
        '__SETUP_SCRIPT__': str(SETUP_SCRIPT.resolve()),
        '__SETUP_CMD__': str(SETUP_CMD.resolve()),
    }
    for key, value in replacements.items():
        setup_ps1 = setup_ps1.replace(key, value)
    SETUP_SCRIPT.write_text(setup_ps1, encoding="utf-8")
    setup_cmd = r'''@echo off
setlocal
set "SCRIPT=%~dp0ML_MicrOptik_Installer.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%"
exit /b %ERRORLEVEL%
'''
    SETUP_CMD.write_text(setup_cmd, encoding="utf-8")
    print(f"OK: setup launcher created: {SETUP_SCRIPT} and {SETUP_CMD}")


def ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def create_shortcut(path: Path, target: Path, description: str, working_dir: Path, icon_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = "; ".join([
        "$shell = New-Object -ComObject WScript.Shell",
        f"$shortcut = $shell.CreateShortcut({ps_quote(str(path))})",
        f"$shortcut.TargetPath = {ps_quote(str(target))}",
        f"$shortcut.WorkingDirectory = {ps_quote(str(working_dir))}",
        f"$shortcut.IconLocation = {ps_quote(str(icon_path) + ',0')}",
        f"$shortcut.Description = {ps_quote(description)}",
        "$shortcut.Save()",
    ])
    run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command])


def create_shortcuts() -> None:
    paths = resolve_windows_paths()
    desktop_dir = paths["desktop_dir"]
    start_menu_dir = paths["start_menu_dir"]
    for obsolete in (
        desktop_dir / "ML MicrOptik Setup.lnk",
        desktop_dir / "Uninstall ML MicrOptik.lnk",
        start_menu_dir / "ML MicrOptik Setup.lnk",
        start_menu_dir / "Uninstall ML MicrOptik.lnk",
    ):
        obsolete.unlink(missing_ok=True)
    create_shortcut(desktop_dir / "ML MicrOptik Installer.lnk", SETUP_CMD, "ML MicrOptik Installer", APP_DIR, EXE)
    create_shortcut(desktop_dir / "ML MicrOptik.lnk", EXE, "ML MicrOptik", APP_DIR, EXE)
    create_shortcut(start_menu_dir / "ML MicrOptik Installer.lnk", SETUP_CMD, "ML MicrOptik Installer", APP_DIR, EXE)
    create_shortcut(start_menu_dir / "ML MicrOptik.lnk", EXE, "ML MicrOptik", APP_DIR, EXE)


def main() -> int:
    print("ML MicrOptik builder and shortcut installer")
    ensure_files()
    build_exe()
    copy_runtime_files()
    refresh_visual_cpp_runtime()
    build_installer_exe()
    create_offline_install_script()
    create_uninstall_script()
    create_setup_launcher_files()
    create_shortcuts()
    print(f"OK: {EXE}")
    print("OK: Desktop and Start Menu contain only the app and installer shortcuts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
