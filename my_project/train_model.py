from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import TenserflowML
from tensorflow.keras.callbacks import Callback
import time


class ProgressCallback(Callback):
    def __init__(self, emit):
        super().__init__()
        self.emit = emit
        self._steps = 0
        self._step = 0
        self._train_start = None
        self._epoch_start = None
        self._epochs = 1
        self._batches = 1

    def _emit(self, message, value=None, **meta):
        self.emit(message, value, meta or None)

    def on_train_begin(self, logs=None):
        self._train_start = time.time()
        self._epochs = int(getattr(self, "params", {}).get("epochs", 1) or 1)
        self._batches = int(getattr(self, "params", {}).get("steps", 1) or 1)
        self._emit("Навчання розпочато", 15, phase="train", epochs=self._epochs, batches=self._batches, elapsed=0, progress=0.0)
        print("[train] on_train_begin")

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.time()
        progress = (epoch / max(self._epochs, 1))
        value = 15 + int(progress * 80)
        self._emit(
            f"Epoch {epoch + 1} почато",
            value,
            phase="epoch",
            epoch=epoch + 1,
            epochs=self._epochs,
            elapsed=time.time() - self._train_start if self._train_start else None,
            progress=progress,
        )
        print(f"[train] on_epoch_begin {epoch + 1}")

    def on_train_batch_begin(self, batch, logs=None):
        self._step = batch
        if batch == 0:
            self._emit("Навчання виконується...", 22, phase="batch", epoch=1, batch=1, batches=self._batches)

    def on_train_batch_end(self, batch, logs=None):
        if logs is None:
            logs = {}
        loss = logs.get("loss")
        acc = logs.get("accuracy") or logs.get("acc")
        batch_total = max(self._batches, 1)
        parts = [f"Batch {batch + 1}/{batch_total}"]
        if loss is not None:
            parts.append(f"loss={loss}")
        if acc is not None:
            parts.append(f"acc={acc}")
        self._emit(
            " | ".join(parts),
            None,
            phase="batch",
            batch=batch + 1,
            batches=batch_total,
            epoch=None,
            epochs=self._epochs,
            elapsed=time.time() - self._epoch_start if self._epoch_start else None,
            progress=None,
            metrics={"loss": loss, "accuracy": acc},
        )

    def on_epoch_end(self, epoch, logs=None):
        epoch_total = self._epochs
        value = 15 + int(((epoch + 1) / max(epoch_total, 1)) * 80)
        loss = None
        acc = None
        val_loss = None
        val_acc = None
        if isinstance(logs, dict):
            loss = logs.get("loss")
            acc = logs.get("accuracy") or logs.get("acc")
            val_loss = logs.get("val_loss")
            val_acc = logs.get("val_accuracy") or logs.get("val_acc")
        parts = [f"Epoch {epoch + 1} завершено"]
        if loss is not None:
            parts.append(f"loss={loss}")
        if acc is not None:
            parts.append(f"acc={acc}")
        if val_loss is not None:
            parts.append(f"val_loss={val_loss}")
        if val_acc is not None:
            parts.append(f"val_acc={val_acc}")
        elapsed = time.time() - self._epoch_start if self._epoch_start else None
        self._emit(
            " | ".join(parts),
            value,
            phase="epoch_end",
            epoch=epoch + 1,
            epochs=epoch_total,
            epoch_duration=elapsed,
            elapsed=elapsed,
            progress=(epoch + 1) / max(epoch_total, 1),
            metrics={"loss": loss, "accuracy": acc, "val_loss": val_loss, "val_accuracy": val_acc},
        )
        print(f"[train] on_epoch_end {epoch + 1}")

    def on_train_end(self, logs=None):
        self._emit("Навчання завершено", 100, phase="done", epochs=self._epochs, batches=self._batches, elapsed=time.time() - self._train_start if self._train_start else None, progress=1.0)
        print("[train] on_train_end")


def train(dataset_path: str, config: dict, progress_cb=None) -> dict:
    cfg = TenserflowML.Config(config)
    if progress_cb is None:
        progress_cb = lambda message, value=None, meta=None: None
    history = TenserflowML.Fit(dataset_path, cfg, callbacks=[ProgressCallback(progress_cb)])
    return {
        "dataset_path": dataset_path,
        "model": "saved as model.keras/model.h5",
        "config": config,
        "history": getattr(history, "history", history or {}),
        "run_directory": getattr(history, "run_directory", ""),
        "classification_report": getattr(
            history, "classification_report", {}
        ),
    }


def validate_config(config: dict) -> None:
    TenserflowML.Config(config).validate()
