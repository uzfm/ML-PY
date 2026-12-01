from __future__ import annotations

import json
import os
import threading
import traceback
import time
from dataclasses import dataclass, asdict
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import re
import gc

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))
import train_model

SETTINGS_PATH = BASE_DIR / "settings.json"
LOG_PATH = BASE_DIR / "app.log"
DEFAULT_SAMPLES_DIR = None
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
    models_root: str = ""
    dataset_path: str = ""
    status: str = "Ready"
    progress: str = ""
    progress_value: int = 0
    eta: str = ""
    epoch_info: str = ""
    metrics: dict | None = None
    last_result: dict | None = None
    analysis: dict | None = None
    busy: bool = False
    training_active: bool = False
    stop_requested: bool = False
    settings: dict | None = None
    sort_result: dict | None = None
    analysis_apply_result: dict | None = None


STATE = AppState()
STATE_LOCK = threading.Lock()
TRAINING_STOP_EVENT = threading.Event()
LOG_LOCK = threading.Lock()
LOG_CONDITION = threading.Condition(LOG_LOCK)
LOG_BUFFER: list[str] = []


def state_dict():
    with STATE_LOCK:
        payload = sanitize_jsonable(asdict(STATE))
    if isinstance(payload.get("last_result"), dict):
        history = payload["last_result"].get("history")
        if isinstance(history, dict):
            payload["last_result"]["history_keys"] = list(history.keys())
            payload["last_result"].pop("history", None)
    payload["model_quality"] = model_quality_summary()
    return payload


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
        STATE.models_root = data.get("models_root", "")
        STATE.dataset_path = data.get("dataset_path", "")
        STATE.settings = data.get("settings", {})
        STATE.status = "Settings loaded"
        STATE.eta = ""
        STATE.epoch_info = ""
        STATE.metrics = None
    log_event(f"[load_settings] ok dataset_path={STATE.dataset_path}")


def _settings_from_payload(payload):
    settings = payload.get("settings")
    if isinstance(settings, dict):
        return settings
    reserved = {"models_root", "dataset_path", "settings"}
    return {key: value for key, value in payload.items() if key not in reserved}


def save_settings(payload):
    settings = dict(_settings_from_payload(payload))
    # The selected legacy weights file is a one-shot training input. Never
    # persist it, otherwise the same old model would be imported on every
    # subsequent application start or training run.
    settings.pop("WeightSource", None)
    try:
        train_model.validate_config(settings)
    except Exception as exc:
        message = str(exc)
        log_event(f"[save_settings] rejected invalid settings: {message}")
        return {"ok": False, "status": message}
    data = {
        "models_root": payload.get("models_root", ""),
        "dataset_path": payload.get("dataset_path", ""),
        "settings": settings,
    }
    SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    with STATE_LOCK:
        STATE.models_root = data["models_root"]
        STATE.dataset_path = data["dataset_path"]
        STATE.settings = data["settings"]
        STATE.status = "Settings saved"
    log_event(f"[save_settings] saved {SETTINGS_PATH}")
    result = state_dict()
    result["ok"] = True
    return result


def discover_model_folders(models_root: str):
    if not models_root:
        return {"ok": False, "message": "Select the Models folder first.", "models": []}
    root = Path(models_root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return {"ok": False, "message": "Models folder not found.", "models": []}
    model_files = {"model.keras", "model.h5", "model.onnx"}
    models = []
    for folder in sorted(root.iterdir(), key=lambda path: path.name.lower()):
        if not folder.is_dir():
            continue
        has_samples = (folder / "SAMPLES").is_dir()
        has_model = any((folder / name).is_file() for name in model_files)
        if not has_samples and not has_model:
            continue
        models.append({
            "name": folder.name,
            "path": str(folder.resolve()),
            "has_samples": has_samples,
            "has_model": has_model,
        })
    return {
        "ok": True,
        "root": str(root),
        "models": models,
        "message": (
            f"Found {len(models)} model folder"
            f"{'s' if len(models) != 1 else ''}."
        ),
    }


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


def selected_keras_model_path(root: Path, config: dict | None = None) -> Path:
    if config is None:
        with STATE_LOCK:
            config = dict(STATE.settings or {})
    try:
        cfg = train_model.TenserflowML.Config(config or {})
        # WeightSource is used only to initialize training. Analysis must
        # load the trained artifact in this folder, not the old weights-only H5.
        cfg.WeightSource = ""
        existing = train_model.TenserflowML.find_saved_model_artifact(
            root, cfg
        )
        return (
            existing
            if existing is not None
            else train_model.TenserflowML.model_artifact_paths(root, cfg)["keras"]
        )
    except Exception:
        return root / "model.keras"


def load_model_for_analysis(root: Path):
    model_path = selected_keras_model_path(root)
    if not model_path.exists():
        return None, f"Selected Keras model `{model_path.name}` not found."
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


def export_selected_model_to_onnx(config: dict):
    root = model_dir()
    if root is None:
        return {"ok": False, "message": "Select a model first."}
    try:
        cfg = train_model.TenserflowML.Config(config)
    except Exception as exc:
        return {"ok": False, "message": str(exc)}
    with STATE_LOCK:
        if STATE.busy:
            return {"ok": False, "message": "Busy with another process right now."}
        STATE.busy = True
        STATE.status = "Exporting selected model to ONNX..."
        STATE.progress = "Exporting selected model to ONNX..."
        STATE.progress_value = 10

    def worker():
        try:
            output = train_model.TenserflowML.export_selected_model_to_onnx(
                root, cfg
            )
            source = train_model.TenserflowML.find_saved_model_artifact(
                root, cfg
            )
            source_name = source.name if source is not None else cfg.ChooseModeMl
            with STATE_LOCK:
                STATE.status = "ONNX export completed"
                STATE.progress = f"ONNX model exported: {output}"
                STATE.progress_value = 100
            log_event(f"ONNX model replaced from {source_name}")
        except Exception as exc:
            with STATE_LOCK:
                STATE.status = "ONNX export failed"
                STATE.progress = f"ONNX export failed: {exc}"
                STATE.progress_value = 0
            log_event(f"ONNX export failed: {exc}")
        finally:
            with STATE_LOCK:
                STATE.busy = False

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "message": "ONNX export started."}


def preprocess_image(path: Path, img_dim: int, colour: str, raw_pixels: bool = False):
    img = Image.open(path).convert("RGB")
    if colour != "RGB":
        img = img.convert("L")
        arr = np.array(img.resize((img_dim, img_dim)), dtype=np.float32)
        arr = arr[..., np.newaxis]
    else:
        img = img.resize((img_dim, img_dim))
        arr = np.array(img, dtype=np.float32)
    if not raw_pixels:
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
        raw_pixels = str(config.get("ChooseModeMl", "")).strip().lower() in {
            "modelbeans", "resfast64"
        }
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
                batch_arrays.append(
                    preprocess_image(file_path, img_dim, colour, raw_pixels)[0]
                )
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


def start_sorting(source_folder: str, output_folder: str, config: dict):
    """Move top-level images into model-predicted class folders in batches."""
    source = Path(source_folder).expanduser().resolve()
    output = Path(output_folder).expanduser().resolve()
    if not source.is_dir():
        return {"ok": False, "message": "Source folder not found."}
    if source == output:
        return {"ok": False, "message": "Source and output folders must be different."}
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
    files = sorted(
        (path for path in source.iterdir() if path.is_file() and path.suffix.lower() in image_exts),
        key=lambda path: path.name.lower(),
    )
    if not files:
        return {"ok": False, "message": "No images found directly in source folder."}
    with STATE_LOCK:
        if STATE.busy:
            return {"ok": False, "message": "Busy with another process right now."}
        STATE.busy = True
        STATE.status = "Sorting images..."
        STATE.progress = "Preparing sorter..."
        STATE.progress_value = 0
        STATE.sort_result = {
            "source": str(source), "output": str(output), "total": len(files),
            "processed": 0, "moved": 0, "errors": 0, "classes": {},
        }

    def worker():
        model = None
        try:
            import tensorflow as tf
            from PIL import Image
            root = Path(STATE.dataset_path)
            model_path = selected_keras_model_path(root, config)
            if not model_path.is_file():
                raise FileNotFoundError(f"Trained model not found: {model_path}")
            labels = load_labels(root)
            if not labels:
                raise FileNotFoundError(f"Labels.txt not found: {root / 'Labels.txt'}")
            model = tf.keras.models.load_model(model_path, compile=False)
            cfg = train_model.TenserflowML.Config(config)
            raw_pixels = str(cfg.ChooseModeMl).strip().lower() in {"modelbeans", "resfast64"}
            batch_size = max(1, int(cfg.BatchSize))
            output.mkdir(parents=True, exist_ok=True)
            class_counts = {}
            previews = {}
            errors = 0
            moved = 0
            for start in range(0, len(files), batch_size):
                batch = files[start:start + batch_size]
                arrays = []
                valid_files = []
                for path in batch:
                    try:
                        arrays.append(preprocess_image(path, cfg.ImgDim, cfg.Colour, raw_pixels)[0])
                        valid_files.append(path)
                    except Exception as exc:
                        errors += 1
                        log_event(f"[sort] read error {path}: {exc}")
                if arrays:
                    predictions = model.predict(np.stack(arrays, axis=0), verbose=0)
                    for path, prediction in zip(valid_files, predictions):
                        index = int(np.argmax(prediction))
                        label = labels[index] if 0 <= index < len(labels) else f"class_{index}"
                        target_dir = output / label
                        target_dir.mkdir(parents=True, exist_ok=True)
                        destination = target_dir / path.name
                        if destination.exists():
                            stem, suffix, counter = path.stem, path.suffix, 2
                            while destination.exists():
                                destination = target_dir / f"{stem}_{counter}{suffix}"
                                counter += 1
                        path.replace(destination)
                        moved += 1
                        class_counts[label] = class_counts.get(label, 0) + 1
                        previews.setdefault(label, str(destination))
                processed = min(start + len(batch), len(files))
                with STATE_LOCK:
                    STATE.progress_value = int(processed * 100 / len(files))
                    STATE.progress = f"Sorted {processed}/{len(files)} images"
                    STATE.sort_result.update({
                        "processed": processed, "moved": moved, "errors": errors,
                        "classes": dict(class_counts), "previews": dict(previews),
                    })
                log_event(f"[sort] batch completed {processed}/{len(files)}")
            with STATE_LOCK:
                STATE.status = "Sorting completed"
                STATE.progress = f"Sorted {moved} images"
                STATE.progress_value = 100
        except Exception as exc:
            log_event(f"[sort] error: {exc}")
            log_event(traceback.format_exc())
            with STATE_LOCK:
                STATE.status = f"Sorting error: {exc}"
                STATE.progress = f"Sorting error: {exc}"
                STATE.progress_value = 0
        finally:
            if model is not None:
                release_keras_model(model)
            with STATE_LOCK:
                STATE.busy = False
            log_event("[sort] finished")

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "message": "Sorting started."}


def open_sort_output(output_folder: str):
    output = Path(output_folder).expanduser().resolve()
    if not output.is_dir():
        return {"ok": False, "message": "Output folder not found."}
    try:
        os.startfile(str(output))
    except Exception as exc:
        return {"ok": False, "message": f"Cannot open output folder: {exc}"}
    return {"ok": True, "message": "Output folder opened."}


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
        STATE.training_active = True
        STATE.stop_requested = False
        STATE.status = "Starting training..."
        STATE.progress = ""
        STATE.progress_value = 0
        STATE.eta = ""
        STATE.metrics = None
        STATE.last_result = None
        epoch_times: list[float] = []
        TRAINING_STOP_EVENT.clear()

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
                    elif meta.get("phase") in {"done", "stopped"} and epoch_times:
                        eta_text = "ETA: 00:00"
                with STATE_LOCK:
                    STATE.progress = message
                    if isinstance(meta, dict) and meta.get("phase") == "epoch_end" and meta.get("epoch") and meta.get("epochs"):
                        completed = int(meta.get("epoch"))
                        total = int(meta.get("epochs"))
                        STATE.progress_value = int((completed / max(total, 1)) * 100)
                    elif value is not None and (
                        not isinstance(meta, dict)
                        or meta.get("phase") in {"train", "done", "stopped"}
                    ):
                        STATE.progress_value = value
                    STATE.eta = eta_text
                    if isinstance(meta, dict):
                        if meta.get("epoch") and meta.get("epochs"):
                            STATE.epoch_info = f"Epoch {meta.get('epoch')}/{meta.get('epochs')}"
                        elif meta.get("phase") in {"done", "stopped"}:
                            STATE.epoch_info = (
                                "Stopped"
                                if meta.get("phase") == "stopped"
                                else "Done"
                            )
                    if metrics is not None:
                        STATE.metrics = metrics
                log_event(f"[progress] {message}")

            result = train_model.train(
                STATE.dataset_path,
                config,
                progress_cb=progress_cb,
                stop_requested=TRAINING_STOP_EVENT.is_set,
            )
            with STATE_LOCK:
                STATE.last_result = result
                stopped = bool(result.get("stopped"))
                STATE.status = (
                    "Training stopped safely"
                    if stopped
                    else "Training completed"
                )
                STATE.progress = (
                    "Stopped by operator. The best completed epoch was saved."
                    if stopped
                    else "Training completed. Open Charts/Analysis to inspect model quality."
                )
                STATE.progress_value = 100
                STATE.eta = "Done"
                STATE.epoch_info = "Stopped" if stopped else "Done"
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
                STATE.training_active = False
                STATE.stop_requested = False
            TRAINING_STOP_EVENT.clear()
            log_event("[worker] finished")

    try:
        threading.Thread(target=worker, daemon=True).start()
        log_event("[start_training] thread started")
        return {"ok": True, "message": "Training started in background."}
    except Exception as exc:
        with STATE_LOCK:
            STATE.busy = False
            STATE.training_active = False
            STATE.stop_requested = False
            STATE.status = f"Training start error: {exc}"
            STATE.progress = f"Training start error: {exc}"
            STATE.progress_value = 0
        TRAINING_STOP_EVENT.clear()
        log_event(f"[start_training] thread start failed: {exc}")
        return {"ok": False, "message": f"Failed to start training: {exc}"}


def stop_training():
    with STATE_LOCK:
        if not STATE.training_active:
            return {
                "ok": False,
                "message": "Training is not running.",
            }
        if STATE.stop_requested:
            return {
                "ok": True,
                "message": "Stop is already requested. Waiting for the current epoch.",
            }
        STATE.stop_requested = True
        STATE.status = "Stopping training safely..."
        STATE.progress = (
            "Stop requested. Finishing the current epoch and saving the best model..."
        )
        STATE.eta = "Stopping after current epoch"
    TRAINING_STOP_EVENT.set()
    log_event("[stop_training] manual stop requested")
    return {
        "ok": True,
        "message": "Stop requested. The current epoch will finish, then the best model will be saved.",
    }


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


def start_analysis_all_classes(config: dict):
    """Analyze every top-level SAMPLES class sequentially in the background."""
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    class_folders = sorted(
        [path for path in root.iterdir() if path.is_dir()],
        key=lambda path: path.name.lower(),
    )
    if not class_folders:
        return {"ok": False, "message": "No class folders found in SAMPLES."}
    with STATE_LOCK:
        if STATE.busy:
            return {"ok": False, "message": "Busy with another process right now."}
        STATE.busy = True
        STATE.status = "Analyzing all classes..."
        STATE.progress = f"Preparing 0/{len(class_folders)} classes..."
        STATE.progress_value = 0
        STATE.eta = "Calculating..."
        STATE.analysis = None

    def worker():
        started_at = time.monotonic()
        combined_predictions: dict[str, list[dict]] = {}
        total_images = 0
        try:
            for class_index, folder in enumerate(class_folders, start=1):
                result = analyze_folder(folder.name, config)
                if not result.get("ok"):
                    raise RuntimeError(
                        f"{folder.name}: {result.get('message', 'analysis failed')}"
                    )
                for label, images in (result.get("predictions") or {}).items():
                    combined_predictions.setdefault(label, []).extend(images)
                    total_images += len(images)
                elapsed = max(time.monotonic() - started_at, 0.001)
                remaining = len(class_folders) - class_index
                eta_seconds = (elapsed / class_index) * remaining
                with STATE_LOCK:
                    STATE.progress_value = int(class_index * 100 / len(class_folders))
                    STATE.progress = (
                        f"Analyzed classes: {class_index}/{len(class_folders)} | "
                        f"images: {total_images}"
                    )
                    STATE.eta = f"ETA: {format_eta(eta_seconds)}"
            labels = load_labels(Path(STATE.dataset_path))
            final_result = {
                "ok": True,
                "folder": "All classes",
                "message": "All classes analyzed",
                "predictions": combined_predictions,
                "tree": build_analysis_tree(labels, combined_predictions),
                "total": total_images,
                "all_classes": True,
            }
            with STATE_LOCK:
                STATE.analysis = final_result
                STATE.status = "All-class analysis completed"
                STATE.progress = (
                    f"Analyzed {len(class_folders)} classes and {total_images} images"
                )
                STATE.progress_value = 100
                STATE.eta = "Done"
        except Exception as exc:
            log_event(f"[analysis-all] error: {exc}")
            log_event(traceback.format_exc())
            with STATE_LOCK:
                STATE.analysis = None
                STATE.status = "All-class analysis failed"
                STATE.progress = f"All-class analysis failed: {exc}"
                STATE.progress_value = 0
                STATE.eta = ""
        finally:
            with STATE_LOCK:
                STATE.busy = False
            log_event("[analysis-all] finished")

    threading.Thread(target=worker, daemon=True).start()
    return {
        "ok": True,
        "message": f"Started analysis of {len(class_folders)} classes.",
        "classes": len(class_folders),
    }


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
    report_descriptions = {
        "confusion_matrix.png": {
            "en": "Shows the number of samples for every Actual → Predicted pair. Use it to find the largest error flows and determine which class pairs require data review.",
            "uk": "Показує кількість зображень для кожної пари Actual → Predicted. Допомагає знайти найбільші потоки помилок і пари класів, які потрібно перевірити.",
        },
        "confusion_matrix_percent.png": {
            "en": "Shows what percentage of each actual class was predicted as every class. It makes recall and class confusion comparable even when class counts differ.",
            "uk": "Показує, який відсоток кожного фактичного класу передбачено як інші класи. Дозволяє порівнювати recall і плутання навіть при різній кількості зображень.",
        },
        "class_metrics.png": {
            "en": "Compares precision, recall and F1 for every class. It reveals false positives, missed defects and the weakest classes.",
            "uk": "Порівнює precision, recall і F1 кожного класу. Виявляє хибні спрацювання, пропущені дефекти та найслабші класи.",
        },
        "class_distribution.png": {
            "en": "Compares actual sample counts with model prediction counts. Large differences reveal over-predicted or under-predicted classes.",
            "uk": "Порівнює фактичну кількість зображень із кількістю передбачень. Великі відмінності показують класи, які модель передбачає занадто часто або рідко.",
        },
        "confidence_distribution.png": {
            "en": "Compares confidence for correct and incorrect predictions. High-confidence errors often indicate label, ROI, preprocessing or taxonomy problems.",
            "uk": "Порівнює впевненість правильних і помилкових передбачень. Помилки з високою впевненістю часто вказують на проблеми розмітки, ROI, preprocessing або структури класів.",
        },
        "embedding_distribution.png": {
            "en": "Projects learned features into two dimensions. Separate clusters suggest clear visual classes; overlap suggests similar classes or inconsistent data.",
            "uk": "Проєктує навчені ознаки у два виміри. Окремі кластери означають чіткі класи, а перекриття — схожі класи або неоднорідні дані.",
        },
        "class_counts.png": {
            "en": "Shows how many independent-test embeddings belong to each class. It exposes class imbalance and unreliable classes with too few samples.",
            "uk": "Показує кількість embedding-зразків незалежного test для кожного класу. Виявляє дисбаланс і класи з недостатньою кількістю даних.",
        },
        "class_intra_distance.png": {
            "en": "Shows the average spread inside each class. A large value means the class is visually inconsistent or contains several subtypes.",
            "uk": "Показує середній розкид усередині кожного класу. Велике значення означає неоднорідний клас або наявність кількох підтипів.",
        },
        "inter_class_distance.png": {
            "en": "Shows distances between class centers. Small distances identify class pairs that are difficult for the model to separate.",
            "uk": "Показує відстані між центрами класів. Малі відстані визначають пари, які моделі важко розділити.",
        },
        "similarity_heatmap.png": {
            "en": "Shows similarity between individual independent-test samples. Blocks outside the expected class area reveal overlap, duplicates or suspicious labels.",
            "uk": "Показує схожість між окремими зображеннями незалежного test. Блоки поза очікуваною областю класу вказують на перекриття, дублікати або підозрілу розмітку.",
        },
        "class_similarity_heatmap.png": {
            "en": "Shows similarity between class centers. It summarizes which complete classes share similar learned features and may need clearer definitions.",
            "uk": "Показує схожість між центрами класів. Узагальнює, які класи мають подібні навчені ознаки та потребують чіткіших правил.",
        },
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
                "descriptions": report_descriptions.get(file.name, {}),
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


def delete_images(relative_paths: list[str]):
    """Delete several selected analysis images after path validation."""
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    root_resolved = root.resolve()
    paths = list(dict.fromkeys(str(path) for path in (relative_paths or [])))
    if not paths:
        return {"ok": False, "message": "No images selected."}
    deleted = []
    errors = []
    for relative_path in paths:
        target = (root_resolved / relative_path).resolve()
        if (
            target == root_resolved
            or root_resolved not in target.parents
            or not target.is_file()
        ):
            errors.append(relative_path)
            continue
        try:
            target.unlink()
            deleted.append(relative_path)
        except Exception as exc:
            errors.append(f"{relative_path}: {exc}")

    with STATE_LOCK:
        if STATE.analysis and STATE.analysis.get("predictions") and deleted:
            deleted_set = set(deleted)
            preds = STATE.analysis["predictions"]
            for label, images in list(preds.items()):
                preds[label] = [
                    image for image in images if image.get("path") not in deleted_set
                ]
            labels = load_labels(Path(STATE.dataset_path))
            STATE.analysis["tree"] = build_analysis_tree(labels, preds)
    log_event(f"[delete_images] deleted={len(deleted)} errors={len(errors)}")
    return {
        "ok": bool(deleted) and not errors,
        "message": f"Deleted {len(deleted)} image(s)." + (
            f" Errors: {len(errors)}." if errors else ""
        ),
        "deleted": len(deleted),
        "errors": errors,
        "state": state_dict(),
    }


def move_images_to_class(relative_paths: list[str], target_class: str):
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    root_resolved = root.resolve()
    target_dir = (root_resolved / target_class).resolve()
    if (
        target_dir.parent != root_resolved
        or not target_dir.exists()
        or not target_dir.is_dir()
    ):
        return {"ok": False, "message": "Invalid target class."}

    normalized_paths = list(dict.fromkeys(str(path) for path in relative_paths))
    if not normalized_paths:
        return {"ok": False, "message": "No images selected."}

    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
    operations: list[tuple[Path, Path, bool]] = []
    reserved_destinations: set[Path] = set()
    for relative_path in normalized_paths:
        source = (root_resolved / relative_path).resolve()
        if (
            source == root_resolved
            or root_resolved not in source.parents
            or not source.exists()
            or not source.is_file()
            or source.suffix.lower() not in image_exts
        ):
            return {
                "ok": False,
                "message": f"Invalid or missing image: {relative_path}",
            }
        source_relative = source.relative_to(root_resolved)
        if len(source_relative.parts) < 2:
            return {"ok": False, "message": f"Image has no source class: {relative_path}"}
        source_class = source_relative.parts[0]
        nested_relative = Path(*source_relative.parts[1:])
        destination = target_dir / nested_relative
        if source == destination:
            continue
        renamed = False
        if destination.exists() or destination in reserved_destinations:
            destination = destination.with_name(
                f"{source_class}__{destination.name}"
            )
            renamed = True
            sequence = 2
            while destination.exists() or destination in reserved_destinations:
                destination = destination.with_name(
                    f"{destination.stem}_{sequence}{destination.suffix}"
                )
                sequence += 1
        destination.parent.mkdir(parents=True, exist_ok=True)
        reserved_destinations.add(destination)
        operations.append((source, destination, renamed))

    if not operations:
        return {
            "ok": False,
            "message": "All selected images are already in the target class.",
        }

    completed: list[tuple[Path, Path]] = []
    try:
        for source, destination, _ in operations:
            source.rename(destination)
            completed.append((source, destination))
    except Exception as exc:
        rollback_errors = []
        for source, destination in reversed(completed):
            try:
                source.parent.mkdir(parents=True, exist_ok=True)
                destination.rename(source)
            except Exception as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        message = f"Failed to move images: {exc}"
        if rollback_errors:
            message += " Rollback errors: " + "; ".join(rollback_errors)
        return {"ok": False, "message": message}

    moved_paths = [
        destination.relative_to(root_resolved).as_posix()
        for _, destination, _ in operations
    ]
    moved_source_paths = [
        source.relative_to(root_resolved).as_posix()
        for source, _, _ in operations
    ]
    moved_source_set = set(moved_source_paths)
    with STATE_LOCK:
        if STATE.analysis and STATE.analysis.get("predictions"):
            predictions = STATE.analysis["predictions"]
            for label, images in list(predictions.items()):
                predictions[label] = [
                    image
                    for image in images
                    if str(image.get("path", "")) not in moved_source_set
                ]
            labels = load_labels(Path(STATE.dataset_path))
            STATE.analysis["tree"] = build_analysis_tree(labels, predictions)
        STATE.status = f"Moved {len(operations)} images to {target_class}"
        STATE.progress = STATE.status
    renamed_count = sum(1 for _, _, renamed in operations if renamed)
    log_event(
        f"[move_images_to_class] target={target_class} "
        f"moved={len(operations)}"
    )
    return {
        "ok": True,
        "message": STATE.status,
        "moved": len(operations),
        "renamed": renamed_count,
        "paths": moved_paths,
        "source_paths": moved_source_paths,
        "state": state_dict(),
    }


def _category_statistics_from_details(details: list[dict]) -> list[dict]:
    grouped_statistics: dict[tuple[str, str, str], dict] = {}
    for detail in details:
        status = str(detail.get("status", ""))
        above_threshold = status.startswith("Moved") or status == "Already correct"
        decision = "Above threshold" if above_threshold else "Below threshold"
        source_path = str(detail.get("source", "")).replace("\\", "/")
        source_class = source_path.split("/", 1)[0] if source_path else "—"
        predicted_class = str(detail.get("predicted_class", ""))
        key = (decision, source_class, predicted_class)
        confidence = float(detail.get("confidence") or 0.0)
        statistic = grouped_statistics.setdefault(key, {
            "decision": decision,
            "source_class": source_class,
            "predicted_class": predicted_class,
            "count": 0,
            "moved": 0,
            "already_correct": 0,
            "confidence_sum": 0.0,
            "confidence_min": confidence,
            "confidence_max": confidence,
        })
        statistic["count"] += 1
        statistic["moved"] += int(status.startswith("Moved"))
        statistic["already_correct"] += int(status == "Already correct")
        statistic["confidence_sum"] += confidence
        statistic["confidence_min"] = min(statistic["confidence_min"], confidence)
        statistic["confidence_max"] = max(statistic["confidence_max"], confidence)
    category_stats = []
    for statistic in grouped_statistics.values():
        statistic["confidence_avg"] = (
            statistic.pop("confidence_sum") / max(statistic["count"], 1)
        )
        category_stats.append(statistic)
    category_stats.sort(key=lambda item: (
        item["decision"] != "Above threshold",
        item["source_class"].lower(),
        item["predicted_class"].lower(),
    ))
    return category_stats


def preview_analysis_predictions(min_confidence: float = 0.9):
    """Build category-level transfer statistics without moving any files."""
    try:
        threshold = float(min_confidence)
    except (TypeError, ValueError):
        return {"ok": False, "message": "Invalid confidence threshold."}
    if not 0.0 <= threshold <= 1.0:
        return {"ok": False, "message": "Confidence threshold must be between 0 and 100%."}
    with STATE_LOCK:
        predictions = {
            str(label): [dict(image) for image in images]
            for label, images in ((STATE.analysis or {}).get("predictions") or {}).items()
        }
    if not any(predictions.values()):
        return {"ok": False, "message": "Run Model Analysis and wait until it completes first."}
    details = []
    eligible = 0
    below_threshold = 0
    already_correct = 0
    for label, images in predictions.items():
        for image in images:
            source = str(image.get("path", ""))
            source_class = source.replace("\\", "/").split("/", 1)[0]
            confidence = float(image.get("score") or 0.0)
            above = label != "__error__" and confidence >= threshold
            correct = above and source_class == label
            if above:
                eligible += 1
            else:
                below_threshold += 1
            if correct:
                already_correct += 1
            details.append({
                "status": (
                    "Already correct"
                    if correct
                    else "Moved (preview)"
                    if above
                    else "Below threshold — left in place"
                ),
                "predicted_class": label,
                "confidence": confidence,
                "source": source,
            })
    return {
        "ok": True,
        "threshold": threshold,
        "analyzed": sum(len(images) for images in predictions.values()),
        "eligible": eligible,
        "will_move": eligible - already_correct,
        "already_correct": already_correct,
        "below_threshold": below_threshold,
        "category_stats": _category_statistics_from_details(details),
    }


def apply_analysis_predictions(
    min_confidence: float = 0.9,
    *,
    allow_busy: bool = False,
    progress_callback=None,
):
    """Move every analyzed image into the class predicted by the model."""
    try:
        threshold = float(min_confidence)
    except (TypeError, ValueError):
        return {"ok": False, "message": "Invalid confidence threshold."}
    if not 0.0 <= threshold <= 1.0:
        return {"ok": False, "message": "Confidence threshold must be between 0 and 100%."}
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    root_resolved = root.resolve()
    with STATE_LOCK:
        if STATE.busy and not allow_busy:
            return {"ok": False, "message": "Busy with another process right now."}
        analysis = STATE.analysis or {}
        predictions = {
            str(label): [dict(image) for image in images]
            for label, images in (analysis.get("predictions") or {}).items()
        }
    if not any(predictions.values()):
        return {
            "ok": False,
            "message": "Run Model Analysis and wait until it completes first.",
        }

    operations: list[tuple[Path, Path, bool, str, float, str]] = []
    reserved_destinations: set[Path] = set()
    unchanged = 0
    below_threshold = 0
    details = []
    for label, images in predictions.items():
        if label == "__error__":
            below_threshold += len(images)
            for image in images:
                details.append({
                    "status": "Prediction error — left in place",
                    "predicted_class": label,
                    "confidence": float(image.get("score") or 0.0),
                    "source": str(image.get("path", "")),
                    "destination": "—",
                })
            continue
        target_dir = (root_resolved / label).resolve()
        if target_dir.parent != root_resolved or not target_dir.is_dir():
            return {"ok": False, "message": f"Predicted class folder not found: {label}"}
        for image in images:
            relative_path = str(image.get("path", ""))
            confidence = float(image.get("score") or 0.0)
            if confidence < threshold:
                below_threshold += 1
                details.append({
                    "status": "Below threshold — left in place",
                    "predicted_class": label,
                    "confidence": confidence,
                    "source": relative_path,
                    "destination": "—",
                })
                continue
            source = (root_resolved / relative_path).resolve()
            if (
                not relative_path
                or root_resolved not in source.parents
                or not source.is_file()
            ):
                return {"ok": False, "message": f"Invalid or missing image: {relative_path}"}
            source_relative = source.relative_to(root_resolved)
            if len(source_relative.parts) < 2:
                return {"ok": False, "message": f"Image has no source class: {relative_path}"}
            source_class = source_relative.parts[0]
            nested_relative = Path(*source_relative.parts[1:])
            destination = target_dir / nested_relative
            if source == destination:
                unchanged += 1
                details.append({
                    "status": "Already correct",
                    "predicted_class": label,
                    "confidence": confidence,
                    "source": relative_path,
                    "destination": relative_path,
                })
                continue
            renamed = False
            if destination.exists() or destination in reserved_destinations:
                destination = destination.with_name(f"{source_class}__{destination.name}")
                renamed = True
                sequence = 2
                while destination.exists() or destination in reserved_destinations:
                    destination = destination.with_name(
                        f"{destination.stem}_{sequence}{destination.suffix}"
                    )
                    sequence += 1
            reserved_destinations.add(destination)
            operations.append((source, destination, renamed, label, confidence, relative_path))

    completed: list[tuple[Path, Path]] = []
    operation_total = len(operations)
    if progress_callback is not None:
        progress_callback(0, operation_total)
    try:
        for operation_index, (source, destination, _, _, _, _) in enumerate(
            operations, start=1
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
            completed.append((source, destination))
            if progress_callback is not None:
                progress_callback(operation_index, operation_total)
    except Exception as exc:
        rollback_errors = []
        for source, destination in reversed(completed):
            try:
                source.parent.mkdir(parents=True, exist_ok=True)
                destination.rename(source)
            except Exception as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        message = f"Failed to apply model predictions: {exc}"
        if rollback_errors:
            message += " Rollback errors: " + "; ".join(rollback_errors)
        return {"ok": False, "message": message}

    moved = len(operations)
    renamed = sum(1 for _, _, was_renamed, _, _, _ in operations if was_renamed)
    for source, destination, was_renamed, label, confidence, relative_path in operations:
        details.append({
            "status": "Moved (renamed)" if was_renamed else "Moved",
            "predicted_class": label,
            "confidence": confidence,
            "source": relative_path,
            "destination": destination.relative_to(root_resolved).as_posix(),
        })
    remaining_predictions = {
        label: [
            image
            for image in images
            if label == "__error__" or float(image.get("score") or 0.0) < threshold
        ]
        for label, images in predictions.items()
    }
    remaining_predictions = {
        label: images for label, images in remaining_predictions.items() if images
    }
    with STATE_LOCK:
        if remaining_predictions:
            STATE.analysis["predictions"] = remaining_predictions
            labels = load_labels(Path(STATE.dataset_path))
            STATE.analysis["tree"] = build_analysis_tree(labels, remaining_predictions)
            STATE.analysis["message"] = "Low-confidence predictions awaiting review"
        else:
            STATE.analysis = None
        STATE.status = (
            f"Applied model predictions: moved {moved}, unchanged {unchanged}, "
            f"below threshold {below_threshold}"
        )
        STATE.progress = STATE.status
    log_event(
        f"[apply_analysis_predictions] threshold={threshold:.3f} moved={moved} "
        f"unchanged={unchanged} below_threshold={below_threshold} renamed={renamed}"
    )
    category_stats = _category_statistics_from_details(details)
    return {
        "ok": True,
        "message": (
            f"Model predictions applied. Moved: {moved}; already correct: {unchanged}; "
            f"below threshold: {below_threshold}; renamed to avoid overwrite: {renamed}."
        ),
        "moved": moved,
        "unchanged": unchanged,
        "below_threshold": below_threshold,
        "renamed": renamed,
        "threshold": threshold,
        "category_stats": category_stats,
        "state": state_dict(),
    }


def start_apply_analysis_predictions(min_confidence: float = 0.9):
    """Apply analyzed predictions in a worker thread with progress and ETA."""
    try:
        threshold = float(min_confidence)
    except (TypeError, ValueError):
        return {"ok": False, "message": "Invalid confidence threshold."}
    with STATE_LOCK:
        if STATE.busy:
            return {"ok": False, "message": "Busy with another process right now."}
        predictions = (STATE.analysis or {}).get("predictions") or {}
        analyzed_total = sum(len(images) for images in predictions.values())
        if analyzed_total == 0:
            return {
                "ok": False,
                "message": "Run Model Analysis and wait until it completes first.",
            }
        STATE.busy = True
        STATE.status = "Applying model predictions..."
        STATE.progress = "Preparing image moves..."
        STATE.progress_value = 0
        STATE.eta = "Calculating..."
        STATE.analysis_apply_result = {
            "status": "running",
            "threshold": threshold,
            "analyzed_total": analyzed_total,
            "processed": 0,
            "total": 0,
            "message": "Preparing image moves...",
        }

    def worker():
        started_at = time.monotonic()

        def report_progress(processed: int, total: int) -> None:
            elapsed = max(time.monotonic() - started_at, 0.001)
            remaining = max(total - processed, 0)
            eta_seconds = (elapsed / processed) * remaining if processed else None
            eta_text = format_eta(eta_seconds) if eta_seconds is not None else "Calculating..."
            percent = int(processed * 100 / total) if total else 100
            message = f"Applying predictions: {processed}/{total} images"
            with STATE_LOCK:
                STATE.progress = message
                STATE.progress_value = percent
                STATE.eta = f"ETA: {eta_text}" if eta_seconds is not None else eta_text
                STATE.analysis_apply_result.update({
                    "processed": processed,
                    "total": total,
                    "percent": percent,
                    "eta": STATE.eta,
                    "message": message,
                })

        try:
            result = apply_analysis_predictions(
                threshold,
                allow_busy=True,
                progress_callback=report_progress,
            )
            with STATE_LOCK:
                STATE.analysis_apply_result = {
                    **result,
                    "status": "completed" if result.get("ok") else "error",
                    "processed": result.get("moved", 0),
                    "percent": 100 if result.get("ok") else 0,
                }
                STATE.status = (
                    "Prediction redistribution completed"
                    if result.get("ok")
                    else "Prediction redistribution failed"
                )
                STATE.progress = result.get("message", STATE.status)
                STATE.progress_value = 100 if result.get("ok") else 0
                STATE.eta = "Done" if result.get("ok") else ""
        except Exception as exc:
            log_event(f"[apply_analysis_predictions-worker] error: {exc}")
            log_event(traceback.format_exc())
            with STATE_LOCK:
                STATE.analysis_apply_result = {
                    "ok": False,
                    "status": "error",
                    "message": str(exc),
                }
                STATE.status = "Prediction redistribution failed"
                STATE.progress = f"Prediction redistribution failed: {exc}"
                STATE.progress_value = 0
                STATE.eta = ""
        finally:
            with STATE_LOCK:
                STATE.busy = False

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "message": "Prediction redistribution started."}


def open_samples_folder(relative_folder: str):
    root = samples_dir()
    if root is None:
        return {"ok": False, "message": "SAMPLES folder not found."}
    root_resolved = root.resolve()
    target = (root_resolved / relative_folder).resolve()
    if (
        target == root_resolved
        or root_resolved not in target.parents
        or not target.exists()
        or not target.is_dir()
    ):
        return {"ok": False, "message": "Invalid analysis folder."}
    try:
        os.startfile(str(target))
    except Exception as exc:
        return {"ok": False, "message": f"Failed to open folder: {exc}"}
    log_event(f"[open_samples_folder] path={target}")
    return {"ok": True, "path": str(target)}














def read_log():
    if not LOG_PATH.exists():
        return ""
    return LOG_PATH.read_text(encoding="utf-8", errors="replace")












if __name__ == "__main__":
    main()
