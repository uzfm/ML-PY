from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import urllib.request
import webbrowser
from pathlib import Path
from tkinter import messagebox
from urllib.parse import urlparse


APP_NAME = "ML Trainer Launcher"
DEFAULT_URL = "http://127.0.0.1:8000/"


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "my_project" / "app.py").exists():
            return exe_dir
        if (exe_dir.parent / "my_project" / "app.py").exists():
            return exe_dir.parent
        return exe_dir
    script_dir = Path(__file__).resolve().parent
    if (script_dir / "my_project" / "app.py").exists():
        return script_dir
    return script_dir.parent


ROOT = app_root()
CONFIG_PATH = ROOT / "launcher_config.json"
SERVER_APP = ROOT / "my_project" / "app.py"
SERVER_EXE = ROOT / "ML_Trainer_Server.exe"
SERVER_CWD = ROOT / "my_project"
STARTUP_OUT = ROOT / "startup.out.txt"
STARTUP_ERR = ROOT / "startup.err.txt"
EDGE_PROFILE = ROOT / ".edge_launcher_profile"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        return {"url": DEFAULT_URL, "app_mode": True}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return {
            "url": data.get("url") or DEFAULT_URL,
            "app_mode": bool(data.get("app_mode", True)),
        }
    except Exception:
        return {"url": DEFAULT_URL, "app_mode": True}


def save_config(url: str, app_mode: bool) -> None:
    CONFIG_PATH.write_text(
        json.dumps({"url": url.strip() or DEFAULT_URL, "app_mode": app_mode}, indent=2),
        encoding="utf-8",
    )


def normalize_url(value: str) -> str:
    url = value.strip() or DEFAULT_URL
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    if not url.endswith("/"):
        url += "/"
    return url


def find_edge() -> str | None:
    candidates = [
        os.environ.get("ProgramFiles", "") + r"\Microsoft\Edge\Application\msedge.exe",
        os.environ.get("ProgramFiles(x86)", "") + r"\Microsoft\Edge\Application\msedge.exe",
        os.environ.get("LocalAppData", "") + r"\Microsoft\Edge\Application\msedge.exe",
        shutil.which("msedge"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def check_connection(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    base = normalize_url(url)
    state_url = base.rstrip("/") + "/api/state"
    try:
        with urllib.request.urlopen(state_url, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            if response.status != 200:
                return False, f"Server answered with status {response.status}: {state_url}"
            try:
                state = json.loads(raw)
            except Exception:
                return True, f"Connection OK\nURL: {state_url}\nServer answered, but state JSON could not be parsed."
            lines = [
                "Connection OK",
                f"URL: {state_url}",
                f"Status: {state.get('status', '-')}",
                f"Dataset: {state.get('dataset_path', '-') or '-'}",
                f"Busy: {state.get('busy', False)}",
            ]
            if state.get("lan_url"):
                lines.append(f"LAN: {state.get('lan_url')}")
            if state.get("public_url"):
                lines.append(f"Public: {state.get('public_url')}")
            return True, "\n".join(lines)
    except Exception as exc:
        return False, f"Connection failed\nURL: {state_url}\nReason: {exc}"


def is_local_url(url: str) -> bool:
    host = (urlparse(normalize_url(url)).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _powershell_pids(pattern: str) -> list[int]:
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Get-CimInstance Win32_Process | Where-Object {{ $_.Name -like 'python*.exe' -and $_.CommandLine -like '*{pattern}*' }} | ForEach-Object {{ $_.ProcessId }}",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return []
    pids = []
    for line in output.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def local_server_pids() -> list[int]:
    pids = set(_powershell_pids(r"my_project\app.py"))
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'ML_Trainer_Server.exe' } | ForEach-Object { $_.ProcessId }",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for line in output.splitlines():
            if line.strip().isdigit():
                pids.add(int(line.strip()))
    except Exception:
        pass
    return sorted(pids)


def launcher_edge_pids() -> list[int]:
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'msedge*.exe' -and $_.CommandLine -like '*.edge_launcher_profile*' } | ForEach-Object { $_.ProcessId }",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return []
    return [int(line.strip()) for line in output.splitlines() if line.strip().isdigit()]


def kill_pids(pids: list[int]) -> int:
    killed = 0
    for pid in sorted(set(pids)):
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            killed += 1
        except Exception:
            pass
    return killed


def kill_process_image(image_name: str) -> int:
    try:
        before = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Name '{Path(image_name).stem}' -ErrorAction SilentlyContinue).Count",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        count_before = int((before.strip() or "0").splitlines()[-1])
    except Exception:
        count_before = 0
    subprocess.run(
        ["taskkill", "/IM", image_name, "/T", "/F"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return count_before


def find_python() -> str | None:
    candidates = [
        ROOT / "python" / "python.exe",
        ROOT / "portable_python" / "python.exe",
        ROOT / "runtime" / "python.exe",
        ROOT / "Python39" / "python.exe",
        ROOT / "Python310" / "python.exe",
        ROOT / "Python311" / "python.exe",
        ROOT / "Python312" / "python.exe",
        shutil.which("python"),
        shutil.which("py"),
        r"C:\Program Files\Python39\python.exe",
        r"C:\Program Files\Python310\python.exe",
        r"C:\Program Files\Python311\python.exe",
        r"C:\Program Files\Python312\python.exe",
    ]
    for candidate in candidates:
        if candidate:
            candidate_path = Path(candidate)
            if candidate_path.exists():
                return str(candidate_path)
    return None


class Launcher(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_NAME)
        self.geometry("700x560")
        self.minsize(680, 530)
        self.configure(bg="#101820")

        cfg = load_config()
        self.url_var = tk.StringVar(value=cfg["url"])
        self.app_mode_var = tk.BooleanVar(value=cfg["app_mode"])
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()

    def _build_ui(self) -> None:
        title = tk.Label(
            self,
            text="ML Trainer Connection",
            bg="#101820",
            fg="#edf6ff",
            font=("Segoe UI", 17, "bold"),
        )
        title.pack(anchor="w", padx=18, pady=(16, 6))

        hint = tk.Label(
            self,
            text="Save the local or network address once, then open the trainer without typing it in the browser.",
            bg="#101820",
            fg="#9fb3c8",
            font=("Segoe UI", 9),
            wraplength=510,
            justify="left",
        )
        hint.pack(anchor="w", padx=18, pady=(0, 12))

        box = self._group("Connection")
        box.pack(fill="x", padx=18, pady=(0, 12))

        tk.Label(
            box,
            text="Works on local and remote computers. Save URL once, check connection, then connect.",
            bg="#101820",
            fg="#9fb3c8",
            font=("Segoe UI", 9),
            wraplength=610,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(8, 8))

        tk.Label(box, text="Trainer URL", bg="#101820", fg="#d7e0ea", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10)
        entry = tk.Entry(
            box,
            textvariable=self.url_var,
            bg="#05080d",
            fg="#ffffff",
            insertbackground="#ffffff",
            relief="flat",
            font=("Segoe UI", 11),
        )
        entry.pack(fill="x", ipady=8, padx=10, pady=(5, 8))

        app_mode = tk.Checkbutton(
            box,
            text="Open as app window when Microsoft Edge is available",
            variable=self.app_mode_var,
            bg="#101820",
            fg="#c8d6e5",
            selectcolor="#05080d",
            activebackground="#101820",
            activeforeground="#ffffff",
            font=("Segoe UI", 9),
        )
        app_mode.pack(anchor="w", padx=10, pady=(0, 10))

        connection_buttons = tk.Frame(box, bg="#101820")
        connection_buttons.pack(fill="x", padx=10, pady=(0, 10))
        self._button(connection_buttons, "Save", self.save).pack(side="left", padx=(0, 8))
        self._button(connection_buttons, "Check Connection", self.check).pack(side="left", padx=(0, 8))
        self._button(connection_buttons, "Connect", self.connect, primary=True).pack(side="left", padx=(0, 8))

        local_box = self._group("Local Server Control")
        local_box.pack(fill="x", padx=18, pady=(0, 10))
        tk.Label(
            local_box,
            text="Local only: these buttons work only on the PC where the Python server folder exists. They do not control a remote server.",
            bg="#101820",
            fg="#f7d06b",
            font=("Segoe UI", 9),
            wraplength=610,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(8, 8))

        local_buttons = tk.Frame(local_box, bg="#101820")
        local_buttons.pack(fill="x", padx=10, pady=(0, 10))
        self._button(local_buttons, "Start Local Server", self.start_local_server).pack(side="left", padx=(0, 8))
        self._button(local_buttons, "Stop Server", self.stop_server).pack(side="left", padx=(0, 8))
        self._button(local_buttons, "Restart Server", self.restart_server).pack(side="left", padx=(0, 8))

        buttons2 = tk.Frame(self, bg="#101820")
        buttons2.pack(fill="x", padx=18, pady=(0, 8))
        self._button(buttons2, "Close", self.destroy).pack(side="right")

        status = tk.Text(
            self,
            bg="#0b1118",
            fg="#8bd17c",
            font=("Segoe UI", 9),
            relief="flat",
            height=7,
            wrap="word",
        )
        status.pack(fill="x", padx=18, pady=(6, 0))
        self.status_text = status
        self.set_status("Ready")

    def _group(self, text: str) -> tk.LabelFrame:
        return tk.LabelFrame(
            self,
            text=text,
            bg="#101820",
            fg="#edf6ff",
            bd=1,
            relief="solid",
            padx=0,
            pady=0,
            font=("Segoe UI", 10, "bold"),
            labelanchor="nw",
        )

    def _button(self, parent: tk.Widget, text: str, command, primary: bool = False) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg="#7cc7ff" if primary else "#172231",
            fg="#061018" if primary else "#eaf1f8",
            activebackground="#9ed7ff" if primary else "#213148",
            activeforeground="#061018" if primary else "#ffffff",
            relief="flat",
            padx=14,
            pady=8,
            font=("Segoe UI", 9, "bold"),
        )

    def save(self) -> None:
        url = normalize_url(self.url_var.get())
        self.url_var.set(url)
        save_config(url, self.app_mode_var.get())
        self.set_status(f"Saved: {url}")

    def check(self) -> None:
        url = normalize_url(self.url_var.get())
        self.url_var.set(url)
        ok, message = check_connection(url)
        self.set_status(message, ok=ok)
        if not ok:
            messagebox.showwarning(APP_NAME, message)

    def start_local_server(self) -> None:
        if not is_local_url(self.url_var.get()):
            messagebox.showinfo(APP_NAME, "Start Local Server works only for localhost/127.0.0.1. For a remote PC, start the server on that remote PC.")
            return
        if check_connection(self.url_var.get(), timeout=0.7)[0]:
            self.set_status("Local server is already running.")
            return
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if SERVER_EXE.exists():
            command = [str(SERVER_EXE)]
            cwd = ROOT
        else:
            python = find_python()
            if not python:
                messagebox.showerror(APP_NAME, "Python was not found and ML_Trainer_Server.exe is missing.")
                return
            if not SERVER_APP.exists():
                messagebox.showerror(APP_NAME, f"Server file not found:\n{SERVER_APP}")
                return
            command = [python, "-B", str(SERVER_APP)]
            cwd = SERVER_CWD
        with STARTUP_OUT.open("a", encoding="utf-8", errors="replace") as out, STARTUP_ERR.open("a", encoding="utf-8", errors="replace") as err:
            subprocess.Popen(command, cwd=str(cwd), stdout=out, stderr=err, creationflags=creationflags)
        self.set_status("Local server is starting. Waiting for connection...")
        threading.Thread(target=self._wait_for_start, daemon=True).start()

    def _wait_for_start(self) -> None:
        last_message = ""
        for _ in range(30):
            ok, message = check_connection(self.url_var.get(), timeout=0.8)
            last_message = message
            if ok:
                self.after(0, lambda msg=message: self.set_status("Local server started.\n" + msg, ok=True))
                return
        err_tail = ""
        if STARTUP_ERR.exists():
            try:
                err_tail = "\n\nstartup.err.txt:\n" + "\n".join(STARTUP_ERR.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])
            except Exception:
                err_tail = ""
        self.after(0, lambda: self.set_status("Local server did not start.\n" + last_message + err_tail, ok=False))

    def stop_server(self) -> None:
        server_count = kill_process_image("ML_Trainer_Server.exe")
        server_count += kill_pids(_powershell_pids(r"my_project\app.py"))
        edge_count = kill_pids(launcher_edge_pids())
        if server_count or edge_count:
            self.set_status(f"Stopped server processes: {server_count}; app windows: {edge_count}")
        else:
            self.set_status("No local server/app window from this launcher was found.", ok=False)

    def restart_server(self) -> None:
        if not is_local_url(self.url_var.get()):
            messagebox.showinfo(APP_NAME, "Restart Server works only for localhost/127.0.0.1. For a remote PC, restart the server on that remote PC.")
            return
        self.stop_server()
        self.after(900, self.start_local_server)

    def connect(self) -> None:
        url = normalize_url(self.url_var.get())
        self.url_var.set(url)
        save_config(url, self.app_mode_var.get())
        if self.app_mode_var.get():
            edge = find_edge()
            if edge:
                profile_dir = EDGE_PROFILE
                profile_dir.mkdir(exist_ok=True)
                subprocess.Popen(
                    [edge, f"--app={url}", f"--user-data-dir={profile_dir}", "--no-first-run"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.set_status(f"Opened app window: {url}")
                return
        webbrowser.open(url)
        self.set_status(f"Opened browser: {url}")

    def set_status(self, message: str, ok: bool = True) -> None:
        self.status_var.set(message)
        if not hasattr(self, "status_text"):
            return
        self.status_text.configure(state="normal", fg="#8bd17c" if ok else "#ff8a80")
        self.status_text.delete("1.0", "end")
        self.status_text.insert("1.0", message)
        self.status_text.configure(state="disabled")


if __name__ == "__main__":
    Launcher().mainloop()
