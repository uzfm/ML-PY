from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / "ML_Trainer_Launcher.py"
LOCAL_SOURCE_FILE = ROOT / "ML_MicrOptik.py"
SERVER_SOURCE_FILE = ROOT / "ML_Trainer_Server.py"
ICON_FILE = ROOT / "AI.ico"
EXE_NAME = "ML_Trainer_Launcher"
LOCAL_EXE_NAME = "ML_MicrOptik"
SERVER_EXE_NAME = "ML_Trainer_Server"
DIST_EXE = ROOT / "dist" / f"{EXE_NAME}.exe"
DIST_LOCAL_EXE = ROOT / "dist" / f"{LOCAL_EXE_NAME}.exe"
DIST_SERVER_EXE = ROOT / "dist" / f"{SERVER_EXE_NAME}.exe"
ROOT_EXE = ROOT / f"{EXE_NAME}.exe"
ROOT_LOCAL_EXE = ROOT / f"{LOCAL_EXE_NAME}.exe"
DIST_DIR = ROOT / "dist"
OBSOLETE_LOCAL_EXES = [
    ROOT / "ML_Trainer_Local.exe",
    DIST_DIR / "ML_Trainer_Local.exe",
]
PACKAGE_FILES = [
    "AI.ico",
    "TenserflowML.py",
    "embedding_analyzer.py",
    "konvertToOnix.py",
    "metric_learning.py",
    "Predict.py",
    "README.md",
    "launcher_config.json",
]
PACKAGE_DIRS = [
    "my_project",
]
EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".edge_launcher_profile",
    ".edge_local_profile",
    "build",
    "dist",
}
EXCLUDE_FILE_NAMES = {
    "app.log",
    "Loader_export.zip",
    "startup.out.txt",
    "startup.err.txt",
}


def fail(message: str) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(1)


def run(command: list[str]) -> subprocess.CompletedProcess:
    print("Running:", " ".join(command))
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if result.returncode != 0:
        fail(f"Command failed with exit code {result.returncode}")
    return result


def ensure_pyinstaller() -> None:
    try:
        run([sys.executable, "-m", "PyInstaller", "--version"])
    except SystemExit:
        fail("PyInstaller not found. Install it with: python -m pip install pyinstaller")


def build_launcher() -> None:
    if not SOURCE_FILE.exists():
        fail(f"Source file not found: {SOURCE_FILE}")
    if not ICON_FILE.exists():
        fail(f"Icon file not found: {ICON_FILE}")

    spec_file = ROOT / f"{EXE_NAME}.spec"
    if spec_file.exists():
        spec_file.unlink()

    run([sys.executable, "-m", "py_compile", str(SOURCE_FILE)])
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--clean",
            "--onefile",
            "--noconsole",
            "--name",
            EXE_NAME,
            "--icon",
            ICON_FILE.name,
            SOURCE_FILE.name,
        ]
    )

    if not DIST_EXE.exists():
        fail(f"Build finished but EXE was not created: {DIST_EXE}")
    shutil.copy2(DIST_EXE, ROOT_EXE)
    print(f"OK: launcher EXE created: {ROOT_EXE}")


def build_local_launcher() -> None:
    if not LOCAL_SOURCE_FILE.exists():
        fail(f"Source file not found: {LOCAL_SOURCE_FILE}")
    spec_file = ROOT / f"{LOCAL_EXE_NAME}.spec"
    if spec_file.exists():
        spec_file.unlink()
    run([sys.executable, "-m", "py_compile", str(LOCAL_SOURCE_FILE)])
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--clean",
            "--onefile",
            "--noconsole",
            "--name",
            LOCAL_EXE_NAME,
            "--icon",
            ICON_FILE.name,
            LOCAL_SOURCE_FILE.name,
        ]
    )
    if not DIST_LOCAL_EXE.exists():
        fail(f"Build finished but EXE was not created: {DIST_LOCAL_EXE}")
    shutil.copy2(DIST_LOCAL_EXE, ROOT_LOCAL_EXE)
    print(f"OK: local EXE created: {ROOT_LOCAL_EXE}")


def build_server() -> None:
    if not SERVER_SOURCE_FILE.exists():
        fail(f"Server source file not found: {SERVER_SOURCE_FILE}")
    spec_file = ROOT / f"{SERVER_EXE_NAME}.spec"
    if spec_file.exists():
        spec_file.unlink()

    run([sys.executable, "-m", "py_compile", str(SERVER_SOURCE_FILE)])
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--clean",
            "--onefile",
            "--console",
            "--name",
            SERVER_EXE_NAME,
            "--icon",
            ICON_FILE.name,
            "--hidden-import",
            "tensorflow",
            "--hidden-import",
            "keras",
            "--hidden-import",
            "sklearn",
            "--hidden-import",
            "PIL",
            "--hidden-import",
            "matplotlib",
            "--hidden-import",
            "tf2onnx",
            SERVER_SOURCE_FILE.name,
        ]
    )
    if not DIST_SERVER_EXE.exists():
        fail(f"Build finished but server EXE was not created: {DIST_SERVER_EXE}")
    print(f"OK: server EXE created: {DIST_SERVER_EXE}")


def ignore_package_noise(directory: str, names: list[str]) -> set[str]:
    ignored = set()
    for name in names:
        path = Path(directory) / name
        if name in EXCLUDE_DIR_NAMES or name in EXCLUDE_FILE_NAMES:
            ignored.add(name)
        elif name.endswith((".pyc", ".pyo", ".tmp", ".log")):
            ignored.add(name)
        elif path.is_dir() and name in {"Loader"}:
            ignored.add(name)
    return ignored


def copy_file_if_exists(name: str) -> None:
    src = ROOT / name
    if not src.exists():
        print(f"SKIP: missing optional file {name}")
        return
    shutil.copy2(src, DIST_DIR / name)


def copy_dir_clean(name: str) -> None:
    src = ROOT / name
    dst = DIST_DIR / name
    if not src.exists():
        print(f"SKIP: missing optional folder {name}")
        return
    if dst.exists():
        try:
            shutil.rmtree(dst)
        except PermissionError:
            fail(f"Cannot update {dst}. Stop the local server/close app windows and run Instal.py again.")
    shutil.copytree(src, dst, ignore=ignore_package_noise)


def copy_portable_python_if_available() -> None:
    if DIST_SERVER_EXE.exists():
        print("OK: server EXE is included; portable Python folder is not required.")
        return
    for folder_name in ["python", "portable_python", "runtime", "Python39", "Python310", "Python311", "Python312"]:
        src = ROOT / folder_name
        if (src / "python.exe").exists():
            dst = DIST_DIR / "python"
            if dst.exists():
                shutil.rmtree(dst)
            print(f"Copying portable Python: {src} -> {dst}")
            shutil.copytree(src, dst, ignore=ignore_package_noise)
            return
    print("WARNING: portable Python folder was not found.")
    print("         dist will work on this PC with installed Python, but another PC needs dist\\python\\python.exe.")


def prepare_dist_package() -> None:
    print("Preparing portable dist folder...")
    if not DIST_DIR.exists():
        DIST_DIR.mkdir(parents=True)

    for target in OBSOLETE_LOCAL_EXES:
        if target.exists():
            target.unlink()
            print(f"REMOVED: obsolete local launcher {target}")

    for name in [".edge_launcher_profile", ".edge_local_profile", "startup.out.txt", "startup.err.txt", "Loader_export.zip", "local_launcher.log"]:
        target = DIST_DIR / name
        if target.is_dir():
            try:
                shutil.rmtree(target)
            except PermissionError:
                fail(f"Cannot remove {target}. Close launcher/app windows and run Instal.py again.")
        elif target.exists():
            try:
                target.unlink()
            except PermissionError:
                fail(f"Cannot remove {target}. Close launcher/app windows and run Instal.py again.")

    for name in PACKAGE_FILES:
        copy_file_if_exists(name)
    if ROOT_EXE.exists():
        shutil.copy2(ROOT_EXE, DIST_DIR / ROOT_EXE.name)
    elif DIST_EXE.exists():
        shutil.copy2(DIST_EXE, DIST_DIR / DIST_EXE.name)
    else:
        fail("Launcher EXE is missing after build.")
    if ROOT_LOCAL_EXE.exists():
        shutil.copy2(ROOT_LOCAL_EXE, DIST_DIR / ROOT_LOCAL_EXE.name)
    elif not DIST_LOCAL_EXE.exists():
        fail("Local launcher EXE is missing after build.")
    for name in PACKAGE_DIRS:
        copy_dir_clean(name)
    copy_portable_python_if_available()

    print(f"OK: portable folder is ready: {DIST_DIR}")


def create_desktop_shortcut() -> None:
    if not DIST_LOCAL_EXE.exists():
        fail(f"Cannot create shortcut; local EXE is missing: {DIST_LOCAL_EXE}")

    def ps_quote(value: Path | str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    shortcut_name = f"{LOCAL_EXE_NAME}.lnk"
    command = "; ".join(
        [
            "$desktop = [Environment]::GetFolderPath('Desktop')",
            f"$shortcutPath = Join-Path $desktop {ps_quote(shortcut_name)}",
            "$shell = New-Object -ComObject WScript.Shell",
            "$shortcut = $shell.CreateShortcut($shortcutPath)",
            f"$shortcut.TargetPath = {ps_quote(DIST_LOCAL_EXE.resolve())}",
            f"$shortcut.WorkingDirectory = {ps_quote(DIST_DIR.resolve())}",
            f"$shortcut.IconLocation = {ps_quote(str(DIST_LOCAL_EXE.resolve()) + ',0')}",
            "$shortcut.Description = 'ML MicrOptik - локальна програма'",
            "$shortcut.Save()",
            "Write-Output $shortcutPath",
        ]
    )
    result = run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            command,
        ]
    )
    shortcut_path = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else shortcut_name
    print(f"OK: desktop shortcut created: {shortcut_path}")


def main() -> int:
    print("ML Trainer Launcher build")
    print(f"Project folder: {ROOT}")
    ensure_pyinstaller()
    build_launcher()
    build_local_launcher()
    build_server()
    prepare_dist_package()
    create_desktop_shortcut()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
