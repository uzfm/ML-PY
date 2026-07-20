from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import quote


APP_NAME = "ML_MicrOptik"
LOCAL_URL = "http://127.0.0.1:8000/"
START_TIMEOUT_SECONDS = 180
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def app_root() -> Path:
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    if (base / "my_project" / "app.py").exists():
        return base
    if (base.parent / "my_project" / "app.py").exists():
        return base.parent
    return base


ROOT = app_root()
SERVER_APP = ROOT / "my_project" / "app.py"
SERVER_EXE = ROOT / "ML_Trainer_Server.exe"
SERVER_CWD = ROOT / "my_project"
LOG_PATH = ROOT / "local_launcher.log"
EDGE_PROFILE = ROOT / ".edge_local_profile"


def show_error(message: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, message, APP_NAME, 0x10)


def log(message: str) -> None:
    try:
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message.rstrip() + "\n")
    except Exception:
        pass


def server_is_ready(timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(LOCAL_URL + "api/state", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def find_edge() -> str | None:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("LocalAppData", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(shutil.which("msedge") or ""),
    ]
    for candidate in candidates:
        if str(candidate) and candidate.is_file():
            return str(candidate)
    return None


def find_python() -> str | None:
    candidates = [
        ROOT / "python" / "python.exe",
        ROOT / "portable_python" / "python.exe",
        ROOT / "runtime" / "python.exe",
        Path(shutil.which("python") or ""),
        Path(shutil.which("py") or ""),
    ]
    for candidate in candidates:
        if str(candidate) and candidate.is_file():
            return str(candidate)
    return None


def start_server(local_token: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["ML_TRAINER_HOST"] = "127.0.0.1"
    env["ML_TRAINER_PORT"] = "8000"
    env["ML_TRAINER_AUTO_OPEN"] = "0"
    env["ML_TRAINER_LOCAL_TOKEN"] = local_token

    if SERVER_EXE.exists():
        command = [str(SERVER_EXE)]
        cwd = ROOT
    else:
        python = find_python()
        if not python or not SERVER_APP.exists():
            raise FileNotFoundError(
                "Не знайдено ML_Trainer_Server.exe і Python-сервер.\n"
                f"Очікуваний файл: {SERVER_APP}"
            )
        command = [python, "-B", str(SERVER_APP)]
        cwd = SERVER_CWD

    output = LOG_PATH.open("a", encoding="utf-8", errors="replace")
    try:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=output,
            stderr=output,
            creationflags=CREATE_NO_WINDOW,
        )
    finally:
        output.close()
    return process


def wait_for_server(process: subprocess.Popen) -> None:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Сервер завершився під час запуску (код {process.returncode}).")
        if server_is_ready():
            return
        time.sleep(0.5)
    raise TimeoutError("Сервер не запустився за 3 хвилини.")


def open_app_window(edge: str, local_token: str) -> subprocess.Popen:
    EDGE_PROFILE.mkdir(parents=True, exist_ok=True)
    app_url = f"{LOCAL_URL}?local_session={quote(local_token)}"
    return subprocess.Popen(
        [
            edge,
            f"--app={app_url}",
            f"--user-data-dir={EDGE_PROFILE}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def edge_profile_pids() -> list[int]:
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process | Where-Object { "
                "$_.Name -like 'msedge*.exe' -and $_.CommandLine -like '*.edge_local_profile*' "
                "} | ForEach-Object { $_.ProcessId }",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception:
        return []
    return [int(line.strip()) for line in output.splitlines() if line.strip().isdigit()]


def stop_process_tree(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
            timeout=15,
        )
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def main() -> int:
    server_process: subprocess.Popen | None = None
    try:
        LOG_PATH.write_text("", encoding="utf-8")
        log(f"start root={ROOT}")

        if server_is_ready():
            raise RuntimeError(
                "Порт 8000 вже зайнятий запущеним ML Trainer.\n\n"
                "Закрий старий сервер або натисни Stop Server у старому launcher і запусти локальну програму ще раз."
            )

        edge = find_edge()
        if not edge:
            raise FileNotFoundError(
                "Microsoft Edge не знайдено.\n"
                "Для локального режиму потрібен Edge, щоб відкрити окреме вікно програми."
            )

        local_token = uuid.uuid4().hex
        server_process = start_server(local_token)
        log(f"server pid={server_process.pid}")
        wait_for_server(server_process)
        log("server ready")

        app_process = open_app_window(edge, local_token)
        log(f"app window pid={app_process.pid}")
        server_process.wait()
        log("app window closed")
        return 0
    except Exception as exc:
        log(f"error: {exc}")
        show_error(f"{exc}\n\nДеталі: {LOG_PATH}")
        return 1
    finally:
        stop_process_tree(server_process)
        log("server stopped")


if __name__ == "__main__":
    raise SystemExit(main())
