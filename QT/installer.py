from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


QT_DIR = Path(__file__).resolve().parent
ROOT = QT_DIR.parent
ENTRY = QT_DIR / "main.py"
ICON = ROOT / "AI.ico"
APP_NAME = "ML_MicrOptik"
DIST_ROOT = QT_DIR / "dist"
BUILD_ROOT = QT_DIR / "build"
APP_DIR = DIST_ROOT / APP_NAME
EXE = APP_DIR / f"{APP_NAME}.exe"


def fail(message: str) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(1)


def run(command: list[str]) -> None:
    print("Running:", " ".join(command))
    result = subprocess.run(command, cwd=str(ROOT), text=True)
    if result.returncode:
        fail(f"Command failed with exit code {result.returncode}")


def ensure_files() -> None:
    for path in (ENTRY, ICON, ROOT / "my_project" / "settings.json"):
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
        "--paths", str(ROOT / "my_project"),
        "--hidden-import", "TenserflowML",
        "--hidden-import", "train_model",
        "--hidden-import", "tensorflow",
        "--hidden-import", "keras",
        "--hidden-import", "sklearn",
        "--hidden-import", "PIL",
        "--hidden-import", "matplotlib.backends.backend_qtagg",
        "--collect-all", "qdarktheme",
        "--collect-all", "tensorflow",
        str(ENTRY),
    ])
    if not EXE.exists():
        fail(f"Build completed but EXE was not created: {EXE}")


def copy_runtime_files() -> None:
    shutil.copy2(ICON, APP_DIR / ICON.name)

    project_dst = APP_DIR / "my_project"
    project_dst.mkdir(parents=True, exist_ok=True)
    for name in ("settings.json", "index.html", "help.html"):
        source = ROOT / "my_project" / name
        if source.exists():
            shutil.copy2(source, project_dst / name)

    # These files are useful beside the build for diagnostics and for modules
    # that are loaded dynamically by the training backend.
    for name in (
        "TenserflowML.py", "embedding_analyzer.py", "konvertToOnix.py",
        "metric_learning.py", "Predict.py", "README.md",
    ):
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, APP_DIR / name)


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

powershell -NoProfile -ExecutionPolicy Bypass -Command "$shell=New-Object -ComObject WScript.Shell; $desktop=[Environment]::GetFolderPath('Desktop'); $menu=Join-Path ([Environment]::GetFolderPath('Programs')) 'ML MicrOptik'; New-Item -ItemType Directory -Force -Path $menu ^| Out-Null; $exe=Join-Path $env:LOCALAPPDATA 'Programs\ML MicrOptik\ML_MicrOptik.exe'; $work=Split-Path $exe; foreach($lnk in @((Join-Path $desktop 'ML MicrOptik.lnk'),(Join-Path $menu 'ML MicrOptik.lnk'))){$s=$shell.CreateShortcut($lnk);$s.TargetPath=$exe;$s.WorkingDirectory=$work;$s.IconLocation=$exe+',0';$s.Description='ML MicrOptik';$s.Save()}"
if errorlevel 1 (
  echo ERROR: Failed to create shortcuts.
  pause
  exit /b 1
)

echo.
echo Installation completed. Python is not required on this computer.
start "" "%INSTALL_DIR%\ML_MicrOptik.exe"
pause
exit /b 0
'''
    script = script.replace("\r\n", "\n").replace("\n", "\r\n")
    (APP_DIR / "INSTALL_ON_THIS_PC.cmd").write_text(script, encoding="utf-8-sig")
    print(f"OK: offline installer created: {APP_DIR / 'INSTALL_ON_THIS_PC.cmd'}")


def ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def create_shortcuts() -> None:
    shortcut_name = "ML MicrOptik.lnk"
    command = "; ".join([
        "$shell = New-Object -ComObject WScript.Shell",
        "$desktop = [Environment]::GetFolderPath('Desktop')",
        "$startMenu = Join-Path ([Environment]::GetFolderPath('Programs')) 'ML MicrOptik'",
        "New-Item -ItemType Directory -Force -Path $startMenu | Out-Null",
        f"$targets = @((Join-Path $desktop {ps_quote(shortcut_name)}), (Join-Path $startMenu {ps_quote(shortcut_name)}))",
        "foreach ($path in $targets) {",
        "$shortcut = $shell.CreateShortcut($path)",
        f"$shortcut.TargetPath = {ps_quote(EXE.resolve())}",
        f"$shortcut.WorkingDirectory = {ps_quote(APP_DIR.resolve())}",
        f"$shortcut.IconLocation = {ps_quote(str(EXE.resolve()) + ',0')}",
        "$shortcut.Description = 'ML MicrOptik'",
        "$shortcut.Save()",
        "Write-Output $path",
        "}",
    ])
    run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command])


def main() -> int:
    print("ML MicrOptik builder and shortcut installer")
    ensure_files()
    build_exe()
    copy_runtime_files()
    refresh_visual_cpp_runtime()
    create_offline_install_script()
    create_shortcuts()
    print(f"OK: {EXE}")
    print("OK: Desktop and Start Menu shortcuts created with the application icon.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
