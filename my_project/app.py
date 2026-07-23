from __future__ import annotations

import json
import threading
import traceback
import webbrowser
import mimetypes
import socket
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from urllib.parse import parse_qs, urlparse
import subprocess
import os
import re
import gc

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))
APP_ROOT = PARENT_DIR if (PARENT_DIR / "ML_Trainer_Launcher.exe").exists() or (PARENT_DIR / "TenserflowML.py").exists() else BASE_DIR

import train_model

SETTINGS_PATH = BASE_DIR / "settings.json"
LOG_PATH = BASE_DIR / "app.log"
INDEX_PATH = BASE_DIR / "index.html"
HELP_PATH = BASE_DIR / "help.html"
DEFAULT_SAMPLES_DIR = None
CONSOLE_HTML = """<!doctype html>
<html lang="uk">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Console</title>
  <style>
    body{margin:0;background:#0b0f14;color:#d7e0ea;font-family:Consolas,Menlo,monospace}
    .bar{position:sticky;top:0;background:#111827;padding:10px 14px;border-bottom:1px solid #233041}
    .log{white-space:pre-wrap;padding:14px;line-height:1.35;min-height:100vh}
    .line{display:block;margin:0 0 2px 0}
    .main{color:#8ab4ff}
    .worker{color:#80cbc4}
    .progress{color:#d7ba7d}
    .warn{color:#f7d06b}
    .error{color:#ff8a80}
    .stderr{color:#ff8a80}
    .good{color:#8bd17c}
    .meta{color:#9fb3c8}
  </style>
</head>
<body>
  <div class="bar">Console</div>
  <div id="log" class="log">Waiting for output...</div>
  <script>
    const log = document.getElementById('log');
    const esc = (s) => String(s)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;');
    const renderLine = (text) => {
      const cls = text.startsWith('[stderr] ') ? 'stderr'
        : text.includes('[worker] error') || text.includes('[worker-analysis] error') || text.includes('Error') ? 'error'
        : text.includes('[progress]') ? 'progress'
        : text.includes('[main]') ? 'main'
        : text.includes('[worker]') || text.includes('[worker-analysis]') ? 'worker'
        : text.includes('⚠') ? 'warn'
        : text.includes('✅') ? 'good'
        : 'meta';
      return `<span class="line ${cls}">${esc(text)}</span>`;
    };
    const es = new EventSource('/api/stream');
    es.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data && data.text) {
          log.innerHTML += renderLine(data.text);
          window.scrollTo(0, document.body.scrollHeight);
        }
      } catch (e) {
        log.innerHTML += renderLine(String(event.data));
      }
    };
    es.onerror = () => {
      log.innerHTML += renderLine('[console] disconnected');
    };
  </script>
</body>
</html>"""


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def log_event(message: str):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean = ANSI_RE.sub("", message)
    line = clean.rstrip("\n") + "\n"
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line)
    with LOG_CONDITION:
        LOG_BUFFER.append(line)
        if len(LOG_BUFFER) > 2000:
            del LOG_BUFFER[:1000]
        LOG_CONDITION.notify_all()
    sys.__stdout__.write(line)
    sys.__stdout__.flush()


def reset_log_file():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("", encoding="utf-8")


class ConsoleStream:
    def __init__(self, prefix: str = ""):
        self.prefix = prefix
        self._buffer = ""

    def write(self, text):
        if not text:
            return
        self._buffer += ANSI_RE.sub("", text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                log_event(self.prefix + line)

    def flush(self):
        if self._buffer.strip():
            log_event(self.prefix + self._buffer)
            self._buffer = ""


@dataclass
class AppState:
    dataset_path: str = ""
    status: str = "Ready"
    progress: str = ""
    progress_value: int = 0
    eta: str = ""
    epoch_info: str = ""
    use_loader_path: bool = False
    metrics: dict | None = None
    last_result: dict | None = None
    analysis: dict | None = None
    busy: bool = False
    settings: dict | None = None


STATE = AppState()
STATE_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
LOG_CONDITION = threading.Condition(LOG_LOCK)
LOG_BUFFER: list[str] = []
SERVER: ThreadingHTTPServer | None = None
SERVER_HOST = os.environ.get("ML_TRAINER_HOST", "0.0.0.0")
SERVER_PORT = int(os.environ.get("ML_TRAINER_PORT", "8000"))
EXTERNAL_PORT = 400
AUTO_OPEN_BROWSER = os.environ.get("ML_TRAINER_AUTO_OPEN", "1").strip().lower() not in {"0", "false", "no"}
LOCAL_SESSION_TOKEN = os.environ.get("ML_TRAINER_LOCAL_TOKEN", "")
LOCAL_SESSION_LOCK = threading.Lock()
LOCAL_SESSION_LAST_SEEN = 0.0
LOCAL_SESSION_STARTED = False
LOCAL_URL = ""
LAN_URL = ""
PUBLIC_URL = ""
RESTART_REQUESTED = False


def state_dict():
    with STATE_LOCK:
        payload = sanitize_jsonable(asdict(STATE))
    if isinstance(payload.get("last_result"), dict):
        history = payload["last_result"].get("history")
        if isinstance(history, dict):
            payload["last_result"]["history_keys"] = list(history.keys())
            payload["last_result"].pop("history", None)
    payload["local_url"] = LOCAL_URL
    payload["lan_url"] = LAN_URL
    payload["public_url"] = PUBLIC_URL
    payload["model_quality"] = model_quality_summary()
    return payload


def touch_local_session(token: str) -> bool:
    global LOCAL_SESSION_LAST_SEEN, LOCAL_SESSION_STARTED
    if not LOCAL_SESSION_TOKEN or token != LOCAL_SESSION_TOKEN:
        return False
    with LOCAL_SESSION_LOCK:
        LOCAL_SESSION_LAST_SEEN = time.monotonic()
        LOCAL_SESSION_STARTED = True
    return True


def local_session_watchdog():
    if not LOCAL_SESSION_TOKEN:
        return
    startup_deadline = time.monotonic() + 60
    while True:
        time.sleep(1)
        with LOCAL_SESSION_LOCK:
            started = LOCAL_SESSION_STARTED
            last_seen = LOCAL_SESSION_LAST_SEEN
        now = time.monotonic()
        if (started and now - last_seen > 5) or (not started and now > startup_deadline):
            log_event("[local-session] app window closed; stopping local server")
            if SERVER is not None:
                SERVER.shutdown()
            return


def history_state():
    with STATE_LOCK:
        history = None
        if isinstance(STATE.last_result, dict):
            history = STATE.last_result.get("history")
    return {"ok": bool(history), "history": sanitize_jsonable(history or {})}


def _parse_percent_or_float(text: str) -> float | None:
    match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*%?", text)
    if not match:
        return None
    value = float(match.group(1))
    return value / 100.0 if "%" in text else value


def _read_settings_accuracy(base: Path) -> float | None:
    settings_file = base / "Settings.txt"
    if not settings_file.exists():
        return None
    try:
        for line in settings_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Overall Model Accuracy:"):
                return _parse_percent_or_float(line)
    except Exception:
        return None
    return None


def _read_independent_test_report(base: Path) -> dict:
    report_file = base / "classification_report" / "classification_report.json"
    if not report_file.is_file():
        return {}
    try:
        payload = json.loads(report_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    result = {
        "test_accuracy": payload.get("accuracy"),
        "test_balanced_accuracy": payload.get("balanced_accuracy"),
        "test_count": payload.get("count"),
        "test_dataset_sha256": payload.get("dataset_sha256"),
    }
    embedding_file = base / "feature_analysis" / "embedding_metrics.json"
    if embedding_file.is_file():
        try:
            embedding = json.loads(
                embedding_file.read_text(encoding="utf-8")
            )
            result["silhouette"] = embedding.get("silhouette_true_labels")
        except Exception:
            pass
    balanced = result.get("test_balanced_accuracy")
    if balanced is not None:
        silhouette = result.get("silhouette")
        separation = (
            max(0.0, min(1.0, float(silhouette) / 0.5))
            if silhouette is not None
            else 0.0
        )
        # Final quality is driven mainly by balanced test correctness; feature
        # separation is a smaller independent-test diagnostic component.
        result["model_quality"] = (
            0.8 * float(balanced) + 0.2 * separation
        )
    return result


def _read_analysis_summary(base: Path) -> dict:
    summary = {}
    report_dirs = [base / "feature_analysis"]
    for report_dir in report_dirs:
        summary_file = report_dir / "summary.txt"
        if not summary_file.exists():
            continue
        try:
            text = summary_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        intra_values = []
        inter_values = []
        for line in text.splitlines():
            if line.startswith("silhouette_true_labels:"):
                summary["silhouette"] = _parse_percent_or_float(line)
            intra = re.search(r"intra_mean=([-+]?\d+(?:\.\d+)?)", line)
            if intra:
                intra_values.append(float(intra.group(1)))
            inter = re.search(r":\s*([-+]?\d+(?:\.\d+)?)\s*$", line)
            if "<->" in line and inter:
                inter_values.append(float(inter.group(1)))
        if intra_values:
            summary["mean_intra_distance"] = sum(intra_values) / len(intra_values)
        if inter_values:
            summary["mean_inter_distance"] = sum(inter_values) / len(inter_values)
        if intra_values and inter_values:
            summary["distance_ratio"] = summary["mean_inter_distance"] / max(summary["mean_intra_distance"], 1e-9)
        # Heuristic embedding score, not classification accuracy. A silhouette
        # near 0.7 and an inter/intra distance ratio near 3 are treated as a
        # strong separation. Keeping the components in the response makes the
        # score explainable instead of a number derived from the PNG itself.
        components = []
        if summary.get("silhouette") is not None:
            silhouette_component = max(0.0, min(1.0, summary["silhouette"] / 0.7))
            summary["silhouette_quality"] = silhouette_component
            components.append((silhouette_component, 0.6))
        if summary.get("distance_ratio") is not None:
            ratio_component = max(0.0, min(1.0, (summary["distance_ratio"] - 1.0) / 2.0))
            summary["distance_quality"] = ratio_component
            components.append((ratio_component, 0.4))
        if components:
            weight_sum = sum(weight for _, weight in components)
            summary["embedding_quality"] = sum(value * weight for value, weight in components) / weight_sum
        summary["report_dir"] = report_dir.name
        break
    return summary


def model_quality_summary():
    with STATE_LOCK:
        base = Path(STATE.dataset_path) if STATE.dataset_path else None
        metrics = dict(STATE.metrics or {})
        analysis = dict(STATE.analysis or {})
    if base is None:
        return {"ok": False, "message": "No dataset folder selected."}
    quality = {
        "ok": True,
        "class_accuracy": metrics.get("accuracy"),
        "val_class_accuracy": metrics.get("val_accuracy"),
        "external_test_accuracy": analysis.get("accuracy"),
        "external_test_expected_label": analysis.get("expected_label"),
        "external_test_total": analysis.get("total"),
    }
    quality.update(_read_independent_test_report(base))
    model_quality = quality.get("model_quality")
    if model_quality is None:
        quality["quality_label"] = "No independent test report yet"
    elif model_quality >= 0.85:
        quality["quality_label"] = "Excellent"
    elif model_quality >= 0.70:
        quality["quality_label"] = "Good"
    elif model_quality >= 0.55:
        quality["quality_label"] = "Needs improvement"
    else:
        quality["quality_label"] = "Poor"
    return quality


def detect_public_ip(timeout: float = 4.0) -> str | None:
    endpoints = [
        "https://api.ipify.org",
        "https://ifconfig.me/ip",
        "https://checkip.amazonaws.com",
    ]
    for url in endpoints:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                value = response.read().decode("utf-8", "ignore").strip()
            if value:
                return value
        except Exception:
            continue
    return None


def sanitize_jsonable(value):
    if isinstance(value, dict):
        return {str(key): sanitize_jsonable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [sanitize_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [sanitize_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            pass
    return value


def json_body(payload) -> bytes:
    return json.dumps(sanitize_jsonable(payload), ensure_ascii=False, default=str).encode("utf-8")


def format_eta(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def load_settings():
    log_event("[load_settings] start")
    if not SETTINGS_PATH.exists():
        log_event("[load_settings] settings.json not found")
        return
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        log_event(f"[load_settings] error: {exc}")
        return
    with STATE_LOCK:
        STATE.dataset_path = data.get("dataset_path", "")
        STATE.settings = data.get("settings", {})
        STATE.use_loader_path = bool(data.get("use_loader_path", False) or data.get("settings", {}).get("use_loader_path", False))
        STATE.status = "Settings loaded"
        STATE.eta = ""
        STATE.epoch_info = ""
        STATE.metrics = None
    log_event(f"[load_settings] ok dataset_path={STATE.dataset_path}")


def _settings_from_payload(payload):
    settings = payload.get("settings")
    if isinstance(settings, dict):
        return settings
    reserved = {"dataset_path", "settings", "use_loader_path"}
    return {key: value for key, value in payload.items() if key not in reserved}


def save_settings(payload):
    settings = _settings_from_payload(payload)
    try:
        train_model.validate_config(settings)
    except Exception as exc:
        message = str(exc)
        log_event(f"[save_settings] rejected invalid settings: {message}")
        return {"ok": False, "status": message}
    data = {
        "dataset_path": payload.get("dataset_path", ""),
        "settings": settings,
        "use_loader_path": bool(payload.get("use_loader_path", False)),
    }
    SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    with STATE_LOCK:
        STATE.dataset_path = data["dataset_path"]
        STATE.settings = data["settings"]
        STATE.use_loader_path = data["use_loader_path"]
        STATE.status = "Settings saved"
    log_event(f"[save_settings] saved {SETTINGS_PATH}")
    result = state_dict()
    result["ok"] = True
    return result


def samples_dir():
    with STATE_LOCK:
        base = Path(STATE.dataset_path) if STATE.dataset_path else None
    if base is None:
        return None
    candidate = base / "SAMPLES"
    return candidate if candidate.exists() and candidate.is_dir() else None


def build_tree(root: Path):
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

    def count_images(path: Path) -> int:
        total = 0
        for child in path.rglob("*"):
            if child.is_file() and child.suffix.lower() in image_exts:
                total += 1
        return total

    def walk(path: Path):
        node = {
            "name": path.name,
            "path": path.relative_to(root).as_posix(),
            "type": "dir" if path.is_dir() else "file",
            "children": [],
            "count": count_images(path) if path.is_dir() else 0,
        }
        if path.is_dir():
            for child in sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
                if child.is_dir():
                    node["children"].append(walk(child))
        return node

    return [walk(child) for child in sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name.lower())) if child.is_dir()]


def list_images(relative_folder: str):
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    target = (root / relative_folder).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        return {"ok": False, "message": "Invalid path."}
    if not target.exists() or not target.is_dir():
        return {"ok": False, "message": "Category not found."}
    images = []
    for file in sorted(target.iterdir(), key=lambda p: p.name.lower()):
        if file.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}:
            images.append({
                "name": file.name,
                "path": file.relative_to(root).as_posix(),
            })
    return {"ok": True, "folder": relative_folder, "images": images}


def model_dir():
    with STATE_LOCK:
        base = Path(STATE.dataset_path) if STATE.dataset_path else None
    if base is None:
        return None
    return base


def load_labels(root: Path):
    labels_path = root / "Labels.txt"
    if not labels_path.exists():
        return []
    return [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_model_for_analysis(root: Path):
    model_path = root / "model.keras"
    if not model_path.exists():
        return None, "Model `model.keras` not found."
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(model_path), None
    except Exception as exc:
        return None, f"Failed to load model: {exc}"


def release_keras_model(model):
    try:
        if model is not None:
            del model
    except Exception:
        pass
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except Exception as exc:
        log_event(f"[release_keras_model] clear_session skipped: {exc}")
    try:
        gc.collect()
    except Exception as exc:
        log_event(f"[release_keras_model] gc skipped: {exc}")


def preprocess_image(path: Path, img_dim: int, colour: str):
    img = Image.open(path).convert("RGB")
    if colour != "RGB":
        img = img.convert("L")
        arr = np.array(img.resize((img_dim, img_dim)), dtype=np.float32)
        arr = arr[..., np.newaxis]
    else:
        img = img.resize((img_dim, img_dim))
        arr = np.array(img, dtype=np.float32)
    arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def build_analysis_tree(labels: list[str], buckets: dict[str, list[dict]]):
    tree = []
    for label in dict.fromkeys(labels):
        imgs = buckets.get(label, [])
        if imgs:
            tree.append({
                "name": label,
                "path": label,
                "type": "dir",
                "count": len(imgs),
                "children": [],
            })
    return tree


def analyze_folder(relative_folder: str, config: dict):
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    target = (root / relative_folder).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        return {"ok": False, "message": "Invalid path."}
    if not target.exists() or not target.is_dir():
        return {"ok": False, "message": "Category not found."}

    model = None
    try:
        with STATE_LOCK:
            STATE.analysis = None
        model, err = load_model_for_analysis(Path(STATE.dataset_path))
        if err:
            return {"ok": False, "message": err}
        labels = load_labels(Path(STATE.dataset_path))
        if not labels:
            return {"ok": False, "message": "Labels.txt for categories not found."}

        img_dim = int(config.get("ImgDim", 100))
        colour = str(config.get("Colour", "RGB"))
        batch_size = max(1, int(config.get("BatchSize", 16)))
        images = list_images(relative_folder).get("images", [])
        if not images:
            return {"ok": True, "folder": relative_folder, "tree": [], "images": [], "message": "No images available for analysis."}

        buckets: dict[str, list[dict]] = {}
        # The top-level SAMPLES directory is the true class name. This makes a
        # manually supplied, independent folder a real labelled test instead of
        # merely showing a collection of predictions.
        expected_label = relative_folder.replace("\\", "/").split("/", 1)[0]
        correct_count = 0
        items = []
        batch_files = []
        batch_arrays = []
        total = len(images)
        for index, img_info in enumerate(images, start=1):
            rel = img_info["path"]
            file_path = (root / rel).resolve()
            try:
                batch_arrays.append(preprocess_image(file_path, img_dim, colour)[0])
                batch_files.append((img_info, rel))
            except Exception as exc:
                label = "__error__"
                score = 0.0
                buckets.setdefault(label, []).append({
                    "name": img_info["name"],
                    "path": rel,
                    "score": score,
                    "predicted": label,
                })
                items.append((index, total, img_info["name"], label, score))
                log_event(f"[analyze] error on {rel}: {exc}")
                continue

            if len(batch_arrays) >= batch_size or index == total:
                try:
                    batch_input = np.stack(batch_arrays, axis=0)
                    preds = model.predict(batch_input, verbose=0)
                    for (batch_img, batch_rel), pred in zip(batch_files, preds):
                        idx = int(np.argmax(pred))
                        label = labels[idx] if 0 <= idx < len(labels) else f"class_{idx}"
                        score = float(np.max(pred))
                        if label == expected_label:
                            correct_count += 1
                        buckets.setdefault(label, []).append({
                            "name": batch_img["name"],
                            "path": batch_rel,
                            "score": score,
                            "predicted": label,
                        })
                        items.append((items.__len__() + 1, total, batch_img["name"], label, score))
                        log_event(f"[analyze] {batch_img['name']} -> {label} ({score:.3f})")
                except Exception as exc:
                    for batch_img, batch_rel in batch_files:
                        label = "__error__"
                        score = 0.0
                        buckets.setdefault(label, []).append({
                            "name": batch_img["name"],
                            "path": batch_rel,
                            "score": score,
                            "predicted": label,
                        })
                        items.append((items.__len__() + 1, total, batch_img["name"], label, score))
                    log_event(f"[analyze] batch error: {exc}")
                finally:
                    batch_arrays = []
                    batch_files = []

            with STATE_LOCK:
                STATE.progress = f"Analysis: {min(index, total)}/{total}"
                STATE.progress_value = int((min(index, total) / total) * 100)
                STATE.analysis = {
                    "ok": True,
                    "folder": relative_folder,
                    "message": "Analysis in progress...",
                    "predictions": buckets,
                    "tree": build_analysis_tree(labels, buckets),
                    "items": items,
                }

        return {
            "ok": True,
            "folder": relative_folder,
            "message": "Analysis completed",
            "predictions": buckets,
            "tree": build_analysis_tree(labels, buckets),
            "items": items,
            "expected_label": expected_label,
            "correct": correct_count,
            "total": len(items),
            "accuracy": (correct_count / len(items)) if items else None,
        }
    finally:
        release_keras_model(model)


def predicted_images(label: str):
    with STATE_LOCK:
        analysis = STATE.analysis or {}
    preds = analysis.get("predictions", {})
    images = preds.get(label, [])
    return {"ok": True, "label": label, "images": images, "count": len(images)}


def select_dataset_folder():
    try:
        from tkinter import Tk, filedialog
    except Exception as exc:
        log_event(f"[select_dataset] tkinter error: {exc}")
        return {"ok": False, "message": f"Tkinter unavailable: {exc}"}

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title="Select dataset folder")
    root.destroy()
    if not folder:
        log_event("[select_dataset] cancelled")
        return {"ok": False, "message": "No folder selected."}
    with STATE_LOCK:
        STATE.dataset_path = folder
        STATE.status = "Folder selected"
    log_event(f"[select_dataset] selected={folder}")
    return {"ok": True, "dataset_path": folder, "state": state_dict()}


def start_training(config):
    log_event(f"[start_training] request config={config}")
    log_event("[start_training] api entered")
    try:
        train_model.validate_config(config)
    except Exception as exc:
        log_event(f"[start_training] rejected invalid settings: {exc}")
        return {"ok": False, "message": str(exc)}
    with STATE_LOCK:
        if STATE.busy:
            log_event("[start_training] rejected busy")
            return {"ok": False, "message": "Training is already running."}
        if not STATE.dataset_path:
            log_event("[start_training] rejected no dataset_path")
            return {"ok": False, "message": "Select the dataset folder first."}
        STATE.busy = True
        STATE.status = "Starting training..."
        STATE.progress = ""
        STATE.progress_value = 0
        STATE.eta = ""
        STATE.metrics = None
        STATE.last_result = None
        epoch_times: list[float] = []

    def worker():
        log_event(f"[worker] start dataset_path={STATE.dataset_path}")
        try:
            log_event("[worker] initializing training pipeline")
            with STATE_LOCK:
                STATE.progress = "Preparing data..."
                STATE.progress_value = 10
            def progress_cb(message: str, value: int | None = None, meta: dict | None = None):
                eta_text = ""
                metrics = None
                if isinstance(meta, dict):
                    raw_metrics = meta.get("metrics") or {}
                    metrics = sanitize_jsonable(raw_metrics) if raw_metrics else None
                    epoch_index = meta.get("epoch")
                    epoch_total = meta.get("epochs")
                    epoch_duration = meta.get("epoch_duration")
                    if meta.get("phase") == "epoch_end" and epoch_duration is not None:
                        duration = float(epoch_duration)
                        epoch_times.append(duration)
                        if len(epoch_times) > 10:
                            del epoch_times[:-10]
                        avg_epoch = sum(epoch_times) / len(epoch_times) if epoch_times else duration
                        if epoch_total is None:
                            epoch_total = len(epoch_times)
                        if epoch_index is not None and epoch_total:
                            remaining_epochs = max(0, int(epoch_total) - int(epoch_index))
                            eta_text = f"ETA: {format_eta(avg_epoch * remaining_epochs)}"
                    elif meta.get("phase") == "done" and epoch_times:
                        eta_text = "ETA: 00:00"
                with STATE_LOCK:
                    STATE.progress = message
                    if isinstance(meta, dict) and meta.get("phase") == "epoch_end" and meta.get("epoch") and meta.get("epochs"):
                        completed = int(meta.get("epoch"))
                        total = int(meta.get("epochs"))
                        STATE.progress_value = int((completed / max(total, 1)) * 100)
                    elif value is not None and (not isinstance(meta, dict) or meta.get("phase") in {"train", "done"}):
                        STATE.progress_value = value
                    STATE.eta = eta_text
                    if isinstance(meta, dict):
                        if meta.get("epoch") and meta.get("epochs"):
                            STATE.epoch_info = f"Epoch {meta.get('epoch')}/{meta.get('epochs')}"
                        elif meta.get("phase") == "done":
                            STATE.epoch_info = "Done"
                    if metrics is not None:
                        STATE.metrics = metrics
                log_event(f"[progress] {message}")

            result = train_model.train(STATE.dataset_path, config, progress_cb=progress_cb)
            with STATE_LOCK:
                STATE.last_result = result
                STATE.status = "Training completed"
                STATE.progress = "Training completed. Open Charts/Analysis to inspect model quality."
                STATE.progress_value = 100
                STATE.eta = "Done"
                log_event(f"[worker] success result={result}")
        except Exception as exc:
            tb = traceback.format_exc()
            with STATE_LOCK:
                STATE.status = f"Error: {exc}"
                STATE.progress = f"Error: {exc}"
                STATE.progress_value = 0
                STATE.eta = ""
            log_event(f"[worker] error: {exc}")
            log_event(tb)
        finally:
            with STATE_LOCK:
                STATE.busy = False
            log_event("[worker] finished")

    try:
        threading.Thread(target=worker, daemon=True).start()
        log_event("[start_training] thread started")
        return {"ok": True, "message": "Training started in background."}
    except Exception as exc:
        with STATE_LOCK:
            STATE.busy = False
            STATE.status = f"Training start error: {exc}"
            STATE.progress = f"Training start error: {exc}"
            STATE.progress_value = 0
        log_event(f"[start_training] thread start failed: {exc}")
        return {"ok": False, "message": f"Failed to start training: {exc}"}


def start_analysis(payload):
    folder = payload.get("folder", "")
    config = payload.get("config", {})
    log_event(f"[start_analysis] request folder={folder} config={config}")
    with STATE_LOCK:
        if STATE.busy:
            return {"ok": False, "message": "Busy with another process right now."}
        if not STATE.dataset_path:
            return {"ok": False, "message": "Select the dataset folder first."}
        STATE.busy = True
        STATE.status = "Starting analysis..."
        STATE.progress = "Preparing analysis..."
        STATE.progress_value = 0
        STATE.analysis = None

    def worker():
        try:
            result = analyze_folder(folder, config)
            with STATE_LOCK:
                STATE.analysis = result if result.get("ok") else None
                STATE.status = result.get("message", "Analysis completed")
                STATE.progress = result.get("message", "")
                STATE.progress_value = 100 if result.get("ok") else 0
            log_event(f"[worker-analysis] result ok={result.get('ok')}")
        except Exception as exc:
            tb = traceback.format_exc()
            with STATE_LOCK:
                STATE.status = f"Analysis error: {exc}"
                STATE.progress = f"Analysis error: {exc}"
                STATE.progress_value = 0
            log_event(f"[worker-analysis] error: {exc}")
            log_event(tb)
        finally:
            with STATE_LOCK:
                STATE.busy = False
            log_event("[worker-analysis] finished")

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "message": "Analysis started."}


def clear_analysis():
    with STATE_LOCK:
        STATE.analysis = None
        STATE.status = "Analysis reset"
        STATE.progress = ""
        STATE.progress_value = 0
    log_event("[clear_analysis] reset")
    return {"ok": True, "state": state_dict()}


def release_model_resources():
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except Exception as exc:
        log_event(f"[release_model_resources] tf clear_session skipped: {exc}")
    try:
        gc.collect()
    except Exception as exc:
        log_event(f"[release_model_resources] gc skipped: {exc}")
    return {"ok": True}


def restart_server_process():
    global RESTART_REQUESTED
    if RESTART_REQUESTED:
        return {"ok": True, "message": "Restart already requested."}
    RESTART_REQUESTED = True

    def _restart():
        time.sleep(0.5)
        try:
            log_event("[restart] launching fresh server process")
            subprocess.Popen(
                [sys.executable, "-B", str(BASE_DIR / "app.py")],
                cwd=str(BASE_DIR),
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
            )
        except Exception as exc:
            log_event(f"[restart] launch failed: {exc}")
        finally:
            try:
                if SERVER is not None:
                    SERVER.shutdown()
            except Exception:
                pass
            os._exit(0)

    threading.Thread(target=_restart, daemon=True).start()
    return {"ok": True, "message": "Server is restarting."}


def metric_reports():
    with STATE_LOCK:
        base = Path(STATE.dataset_path) if STATE.dataset_path else None
    if base is None:
        return {"ok": False, "message": "Model folder not selected."}
    candidates = [
        base / "classification_report",
        base / "feature_analysis",
    ]
    allowed_report_names = {
        "confusion_matrix.png",
        "confusion_matrix_percent.png",
        "class_metrics.png",
        "class_distribution.png",
        "confidence_distribution.png",
        "embedding_distribution.png",
        "class_counts.png",
        "class_intra_distance.png",
        "inter_class_distance.png",
        "similarity_heatmap.png",
        "class_similarity_heatmap.png",
    }
    report_titles = {
        "confusion_matrix.png": "Confusion matrix — sample count",
        "confusion_matrix_percent.png": "Confusion matrix — recall percentage",
        "class_metrics.png": "Precision, recall and F1 by class",
        "class_distribution.png": "Actual samples vs model predictions",
        "confidence_distribution.png": "Confidence of correct and incorrect predictions",
        "embedding_distribution.png": "Embedding distribution — independent test",
        "class_counts.png": "Embedding samples by class",
        "class_intra_distance.png": "Mean distance inside each class",
        "inter_class_distance.png": "Distance between class centers",
        "similarity_heatmap.png": "Similarity between independent test samples",
        "class_similarity_heatmap.png": "Similarity between class centers",
    }
    files = []
    for folder in candidates:
        if not folder.exists() or not folder.is_dir():
            continue
        # Reports are generated directly in this directory. Never scan
        # SAMPLES or recurse into dataset folders: loading thousands of source
        # images into the reports tab freezes the interface during tab changes.
        for file in sorted(folder.iterdir(), key=lambda path: path.name.lower()):
            if not file.is_file() or file.name not in allowed_report_names:
                continue
            rel = file.relative_to(base).as_posix()
            files.append({
                "name": rel,
                "display_name": report_titles.get(file.name, file.stem),
                "url": "/api/file?path=" + rel + "&v=" + str(int(file.stat().st_mtime)),
            })
    return {"ok": True, "files": files}


def chart_points(values):
    points = []
    for i, value in enumerate(values or [], start=1):
        try:
            points.append([i, float(value)])
        except Exception:
            continue
    return points


def delete_image(relative_path: str):
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    target = (root / relative_path).resolve()
    root_resolved = root.resolve()
    if target == root_resolved or root_resolved not in target.parents:
        return {"ok": False, "message": "Invalid path."}
    if not target.exists() or not target.is_file():
        return {"ok": False, "message": "File not found."}
    try:
        target.unlink()
    except Exception as exc:
        return {"ok": False, "message": f"Failed to delete file: {exc}"}

    with STATE_LOCK:
        if STATE.analysis and STATE.analysis.get("predictions"):
            preds = STATE.analysis["predictions"]
            changed = False
            for label, imgs in list(preds.items()):
                filtered = [img for img in imgs if img.get("path") != relative_path]
                if len(filtered) != len(imgs):
                    preds[label] = filtered
                    changed = True
            if changed:
                labels = load_labels(Path(STATE.dataset_path))
                STATE.analysis["tree"] = build_analysis_tree(labels, preds)
    log_event(f"[delete_image] deleted={relative_path}")
    return {"ok": True, "message": "Image deleted.", "state": state_dict()}


def import_remote_archive(data: bytes, archive_name: str = "upload.zip"):
    if not data:
        return {"ok": False, "message": "Empty archive."}
    target = (APP_ROOT / "Loader").resolve()
    target.mkdir(parents=True, exist_ok=True)
    temp_zip = target / archive_name
    temp_zip.write_bytes(data)
    try:
        with zipfile.ZipFile(temp_zip, "r") as zf:
            for member in zf.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    continue
                dest = (target / member.filename).resolve()
                if target not in dest.parents and dest != target:
                    continue
                if member.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    finally:
        try:
            temp_zip.unlink(missing_ok=True)
        except Exception:
            pass
    with STATE_LOCK:
        STATE.dataset_path = str(target)
        STATE.use_loader_path = True
        STATE.status = "Archive uploaded"
        STATE.progress = f"Loader: {target.as_posix()}"
    log_event(f"[remote-upload] extracted to {target}")
    sample_listing = [p.name for p in list(target.iterdir())[:20]]
    return {"ok": True, "message": "Archive uploaded and extracted.", "loader": target.as_posix(), "items": sample_listing, "state": state_dict()}


def loader_info():
    loader = (APP_ROOT / "Loader").resolve()
    exists = loader.exists() and loader.is_dir()
    def has_model_file(path: Path) -> bool:
        model_names = {"model.keras", "best_model.keras", "model.h5", "best_model.h5"}
        if not path.exists() or not path.is_dir():
            return False
        for child in path.rglob("*"):
            if child.is_file() and child.name in model_names:
                return True
        return False

    def walk(path: Path):
        children = []
        try:
            entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except Exception:
            entries = []
        for child in entries:
            if child.is_file():
                continue
            node = {
                "name": child.name,
                "path": child.relative_to(loader).as_posix(),
                "type": "dir",
            }
            node["children"] = []
            node["count"] = sum(1 for item in child.rglob("*") if item.is_file())
            node["has_model"] = has_model_file(child)
            children.append(node)
        return children

    tree = walk(loader) if exists else []
    has_model = has_model_file(loader)
    return {"ok": True, "loader": loader.as_posix(), "exists": exists, "has_model": has_model, "tree": tree}


def delete_loader_item(relative_path: str):
    loader = (APP_ROOT / "Loader").resolve()
    if not loader.exists() or not loader.is_dir():
        return {"ok": False, "message": "Loader not found."}
    target = (loader / relative_path).resolve()
    if target == loader or loader not in target.parents:
        return {"ok": False, "message": "Invalid path."}
    if not target.exists():
        return {"ok": False, "message": "File or folder not found."}
    try:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    except Exception as exc:
        return {"ok": False, "message": f"Failed to delete: {exc}"}
    with STATE_LOCK:
        if Path(STATE.dataset_path).resolve() == target:
            STATE.dataset_path = str(loader)
        STATE.status = "Loader item deleted"
    log_event(f"[loader] deleted {relative_path}")
    return {"ok": True, "message": "Item deleted.", "state": state_dict(), "loader": loader_info()}


def clear_loader():
    loader = (APP_ROOT / "Loader").resolve()
    if not loader.exists():
        return {"ok": True, "message": "Loader is already empty.", "state": state_dict()}
    for child in sorted(loader.iterdir(), key=lambda p: len(p.parts), reverse=True):
        try:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        except Exception:
            pass
    try:
        loader.rmdir()
    except Exception:
        pass
    with STATE_LOCK:
        if Path(STATE.dataset_path).resolve() == loader:
            STATE.dataset_path = ""
        STATE.use_loader_path = False
        STATE.status = "Loader cleared"
    log_event(f"[loader] cleared {loader}")
    return {"ok": True, "message": "Loader cleared.", "state": state_dict()}


def export_loader():
    loader = (APP_ROOT / "Loader").resolve()
    if not loader.exists() or not loader.is_dir():
        return {"ok": False, "message": "Loader not found."}
    archive = APP_ROOT / "Loader_export.zip"
    if archive.exists():
        try:
            archive.unlink()
        except Exception:
            pass
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in loader.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(loader).as_posix())
    return {"ok": True, "message": "Loader packaged into ZIP.", "archive": archive.as_posix(), "state": state_dict()}


def loader_export_path():
    archive = APP_ROOT / "Loader_export.zip"
    if not archive.exists():
        res = export_loader()
        if not res.get("ok"):
            return None, res.get("message", "Failed to create archive.")
    return archive, None


def read_log():
    if not LOG_PATH.exists():
        return ""
    return LOG_PATH.read_text(encoding="utf-8", errors="replace")


def safe_sample_path(relative_path: str):
    root = samples_dir()
    if root is None:
        return None
    target = (root / relative_path).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        return None
    return target if target.exists() and target.is_file() else None


def safe_dataset_file(relative_path: str):
    with STATE_LOCK:
        base = Path(STATE.dataset_path) if STATE.dataset_path else None
    if base is None:
        return None
    target = (base / relative_path).resolve()
    root_resolved = base.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        return None
    return target if target.exists() and target.is_file() else None


def stream_log(handler):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "keep-alive")
    handler.end_headers()

    sent = 0
    try:
        while True:
            with LOG_CONDITION:
                LOG_CONDITION.wait(timeout=1.0)
                new_lines = LOG_BUFFER[sent:]
                sent = len(LOG_BUFFER)
            for line in new_lines:
                payload = json.dumps({"text": line}, ensure_ascii=False)
                handler.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            handler.wfile.flush()
    except Exception:
        return


class Handler(BaseHTTPRequestHandler):
    def _send(self, status=200, content_type="application/json; charset=utf-8", body=b""):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = INDEX_PATH.read_bytes()
            self._send(200, "text/html; charset=utf-8", body)
            return
        if parsed.path == "/console":
            self._send(200, "text/html; charset=utf-8", CONSOLE_HTML.encode("utf-8"))
            return
        if parsed.path == "/help.html":
            self._send(200, "text/html; charset=utf-8", HELP_PATH.read_bytes())
            return
        if parsed.path == "/api/state":
            body = json_body(state_dict())
            self._send(body=body)
            return
        if parsed.path == "/api/local-heartbeat":
            token = parse_qs(parsed.query).get("token", [""])[0]
            ok = touch_local_session(token)
            self._send(200 if ok else 403, body=json_body({"ok": ok}))
            return
        if parsed.path == "/api/history":
            body = json_body(history_state())
            self._send(body=body)
            return
        if parsed.path == "/api/log":
            body = json_body({"ok": True, "log": read_log()})
            self._send(body=body)
            return
        if parsed.path == "/api/tree":
            root = samples_dir()
            if root is None:
                self._send(body=json_body({"ok": False, "message": "SAMPLES folder not found."}))
                return
            body = json_body({"ok": True, "tree": build_tree(root)})
            self._send(body=body)
            return
        if parsed.path == "/api/images":
            qs = parse_qs(parsed.query)
            folder = qs.get("folder", [""])[0]
            body = json_body(list_images(folder))
            self._send(body=body)
            return
        if parsed.path == "/api/analysis/images":
            qs = parse_qs(parsed.query)
            label = qs.get("label", [""])[0]
            body = json_body(predicted_images(label))
            self._send(body=body)
            return
        if parsed.path == "/api/analysis/result":
            with STATE_LOCK:
                analysis = STATE.analysis or {}
            body = json_body({"ok": bool(analysis), "analysis": analysis})
            self._send(body=body)
            return
        if parsed.path == "/api/sample":
            qs = parse_qs(parsed.query)
            rel = qs.get("path", [""])[0]
            sample = safe_sample_path(rel)
            if sample is None:
                self._send(404, "text/plain; charset=utf-8", b"Not found")
                return
            data = sample.read_bytes()
            ctype = mimetypes.guess_type(sample.name)[0] or "application/octet-stream"
            self._send(200, ctype, data)
            return
        if parsed.path == "/api/file":
            qs = parse_qs(parsed.query)
            rel = qs.get("path", [""])[0]
            sample = safe_dataset_file(rel)
            if sample is None:
                self._send(404, "text/plain; charset=utf-8", b"Not found")
                return
            data = sample.read_bytes()
            ctype = mimetypes.guess_type(sample.name)[0] or "application/octet-stream"
            self._send(200, ctype, data)
            return
        if parsed.path == "/api/loader/info":
            body = json_body(loader_info())
            self._send(body=body)
            return
        if parsed.path == "/api/loader/download":
            archive, err = loader_export_path()
            if archive is None:
                self._send(404, "text/plain; charset=utf-8", err.encode("utf-8"))
                return
            data = archive.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Disposition", 'attachment; filename="Loader_export.zip"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/stream":
            stream_log(self)
            return
        if parsed.path == "/api/metric/reports":
            body = json_body(metric_reports())
            self._send(body=body)
            return
        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        if parsed.path == "/api/upload-archive":
            data = self.rfile.read(length) if length else b""
            archive_name = self.headers.get("X-Archive-Name", "upload.zip")
            body = json_body(import_remote_archive(data, archive_name))
            self._send(body=body)
            return

        raw = self.rfile.read(length).decode("utf-8") if length else ""
        payload = json.loads(raw or "{}")

        if parsed.path == "/api/save":
            result = save_settings(payload)
            body = json_body({
                "ok": bool(result.get("ok", True)),
                "state": result,
                "message": result.get("status", ""),
            })
            self._send(body=body)
            return
        if parsed.path == "/api/select":
            body = json_body(select_dataset_folder())
            self._send(body=body)
            return
        if parsed.path == "/api/start":
            body = json_body(start_training(payload))
            self._send(body=body)
            return
        if parsed.path == "/api/analyze":
            body = json_body(start_analysis(payload))
            self._send(body=body)
            return
        if parsed.path == "/api/analysis/clean":
            body = json_body(clear_analysis())
            self._send(body=body)
            return
        if parsed.path == "/api/release-model":
            body = json_body(release_model_resources())
            self._send(body=body)
            return
        if parsed.path == "/api/restart-server":
            body = json_body(restart_server_process())
            self._send(body=body)
            return
        if parsed.path == "/api/metric/reports":
            body = json_body(metric_reports())
            self._send(body=body)
            return
        if parsed.path == "/api/delete-image":
            body = json_body(delete_image(payload.get("path", "")))
            self._send(body=body)
            return
        if parsed.path == "/api/loader/clear":
            body = json_body(clear_loader())
            self._send(body=body)
            return
        if parsed.path == "/api/loader/export":
            body = json_body(export_loader())
            self._send(body=body)
            return
        if parsed.path == "/api/loader/delete":
            body = json_body(delete_loader_item(payload.get("path", "")))
            self._send(body=body)
            return
        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def log_message(self, format, *args):
        return


def main():
    global SERVER, LOCAL_URL, LAN_URL, PUBLIC_URL
    reset_log_file()
    sys.stdout = ConsoleStream()
    sys.stderr = ConsoleStream("[stderr] ")
    log_event(f"[main] start cwd={Path.cwd()} argv={sys.argv}")
    load_settings()
    SERVER = ThreadingHTTPServer((SERVER_HOST, SERVER_PORT), Handler)
    SERVER.daemon_threads = True
    if LOCAL_SESSION_TOKEN:
        threading.Thread(target=local_session_watchdog, daemon=True).start()
    LOCAL_URL = f"http://127.0.0.1:{SERVER_PORT}/"
    local_only = SERVER_HOST in {"127.0.0.1", "localhost", "::1"}
    if local_only:
        LAN_URL = ""
        PUBLIC_URL = ""
    else:
        local_ip = "127.0.0.1"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                local_ip = s.getsockname()[0]
        except Exception:
            pass
        LAN_URL = f"http://{local_ip}:{SERVER_PORT}/"
        public_ip = detect_public_ip()
        PUBLIC_URL = f"http://{public_ip}:{EXTERNAL_PORT}/" if public_ip else ""
    log_event(f"[main] server listen={SERVER_HOST}:{SERVER_PORT}")
    log_event(f"[main] local={LOCAL_URL}")
    log_event(f"[main] lan={LAN_URL}")
    if PUBLIC_URL:
        log_event(f"[main] public={PUBLIC_URL}")
    else:
        log_event("[main] public ip unavailable")

    if AUTO_OPEN_BROWSER:
        webbrowser.open(LOCAL_URL, new=1, autoraise=True)
    print(f"Open: {LOCAL_URL}")
    print(f"LAN: {LAN_URL}")
    if PUBLIC_URL:
        print(f"PUBLIC: {PUBLIC_URL}")
    try:
        SERVER.serve_forever()
    except KeyboardInterrupt:
        log_event("[main] keyboard interrupt")
    finally:
        SERVER.server_close()


if __name__ == "__main__":
    main()
