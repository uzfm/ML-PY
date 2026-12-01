from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from embedding_analyzer import EmbeddingAnalyzer


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SampleRecord:
    path: Path
    relative_path: str
    class_name: str
    label: int
    group_id: str
    source: str = "main"


@dataclass
class DataBundle:
    train_dataset: tf.data.Dataset
    validation_dataset: tf.data.Dataset
    test_dataset: tf.data.Dataset
    class_names: list[str]
    train_records: list[SampleRecord]
    validation_records: list[SampleRecord]
    test_records: list[SampleRecord]
    class_weights: dict[int, float] | None
    effective_batch_size: int
    dataset_hash: str


def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def config_snapshot(config) -> dict:
    result = {}
    for key, value in vars(config).items():
        if key.startswith("_"):
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
    return result


def create_run_directory(model_root: str | Path, config) -> Path:
    mode = re.sub(r"[^A-Za-z0-9_-]+", "_", str(config.ChooseModeMl))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_directory = Path(model_root) / "training_runs" / f"{stamp}_{mode}"
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / "config.json").write_text(
        json.dumps(config_snapshot(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    source_root = Path(__file__).resolve().parent
    source_files = {}
    for name in ("professional_training.py", "TenserflowML.py", "konvertToOnix.py"):
        source = source_root / name
        if source.is_file():
            source_files[name] = _file_sha256(source)
    git_commit = None
    git_dirty = None
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        git_dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=source_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except Exception:
        pass
    environment = {
        "created_at": datetime.now().astimezone().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "keras": getattr(tf.keras, "__version__", "bundled-with-tensorflow"),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
        "git_commit": git_commit,
        "git_worktree_dirty": git_dirty,
        "source_sha256": source_files,
    }
    (run_directory / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_directory


def _extract_group_id(
    class_directory: Path,
    image_path: Path,
    source: str,
    pattern: str,
) -> str:
    relative = image_path.relative_to(class_directory)
    if source == "parent_folder":
        if len(relative.parts) < 2:
            # Flat datasets remain fully supported. The existing file name is
            # used as an in-memory group ID; no rename or extra directory is
            # required and source files are never modified.
            return f"flat:{class_directory.name}/{relative.as_posix()}"
        return relative.parts[0]

    if source == "filename_regex":
        match = re.search(pattern, image_path.stem)
        if match is None:
            raise ValueError(
                f"GroupRegex did not match file name '{image_path.name}'."
            )
        if "group" in match.groupdict():
            value = match.group("group")
        elif match.groups():
            value = match.group(1)
        else:
            value = match.group(0)
        if not value:
            raise ValueError(f"Empty group ID extracted from '{image_path.name}'.")
        return value

    raise ValueError(f"Unsupported GroupSource: {source}")


def _samples_directory(path: str | Path, purpose: str) -> Path:
    root = Path(path).expanduser().resolve()
    candidate = root / "SAMPLES"
    if candidate.is_dir():
        root = candidate
    if not root.is_dir():
        raise ValueError(f"{purpose} folder not found: {root}")
    return root


def collect_samples(
    samples_root: str | Path,
    config,
    expected_class_names: list[str] | None = None,
    source_name: str = "main",
) -> tuple[list[SampleRecord], list[str]]:
    root = Path(samples_root)
    if not root.is_dir():
        raise ValueError(f"SAMPLES folder not found: {root}")

    discovered_directories = sorted(
        [path for path in root.iterdir() if path.is_dir()],
        key=lambda path: path.name.casefold(),
    )
    if len(discovered_directories) < 2:
        raise ValueError("At least two class folders are required in SAMPLES.")

    if expected_class_names is None:
        class_names = [path.name for path in discovered_directories]
        class_directories = discovered_directories
    else:
        expected = list(expected_class_names)
        discovered_by_name = {path.name: path for path in discovered_directories}
        missing = [name for name in expected if name not in discovered_by_name]
        extra = [name for name in discovered_by_name if name not in expected]
        if missing or extra:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing))
            if extra:
                details.append("unexpected: " + ", ".join(sorted(extra)))
            raise ValueError(
                f"{source_name} classes must exactly match the training classes "
                f"({'; '.join(details)})."
            )
        class_names = expected
        class_directories = [discovered_by_name[name] for name in expected]

    records: list[SampleRecord] = []
    split_mode = str(config.SplitMode).strip().lower()
    group_source = str(config.GroupSource).strip().lower()
    group_pattern = str(config.GroupRegex)

    for label, class_directory in enumerate(class_directories):
        image_paths = sorted(
            [
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda path: str(path.relative_to(root)).casefold(),
        )
        if not image_paths:
            raise ValueError(f"Class '{class_directory.name}' contains no images.")

        for image_path in image_paths:
            if split_mode == "group":
                group_id = _extract_group_id(
                    class_directory, image_path, group_source, group_pattern
                )
            else:
                group_id = image_path.relative_to(class_directory).as_posix()
            local_relative = image_path.relative_to(root).as_posix()
            manifest_relative = (
                local_relative
                if source_name == "main"
                else f"{source_name}/{local_relative}"
            )
            records.append(
                SampleRecord(
                    path=image_path.resolve(),
                    relative_path=manifest_relative,
                    class_name=class_directory.name,
                    label=label,
                    group_id=str(group_id),
                    source=source_name,
                )
            )
    return records, class_names


def _split_random(records: list[SampleRecord], config):
    class_counts: dict[str, int] = {}
    for record in records:
        class_counts[record.class_name] = class_counts.get(record.class_name, 0) + 1
    too_small = {
        name: count for name, count in class_counts.items() if count < 3
    }
    if too_small:
        detail = ", ".join(
            f"{name}={count}" for name, count in sorted(too_small.items())
        )
        raise ValueError(
            "Stratified train/validation/test requires at least 3 images per "
            f"class; insufficient classes: {detail}."
        )
    indices = np.arange(len(records))
    labels = np.asarray([record.label for record in records])
    holdout = float(config.ValidSplit) + float(config.TestSplit)
    try:
        train_indices, holdout_indices = train_test_split(
            indices,
            test_size=holdout,
            random_state=config.RandomSeed,
            stratify=labels,
        )
        test_fraction_of_holdout = float(config.TestSplit) / holdout
        validation_indices, test_indices = train_test_split(
            holdout_indices,
            test_size=test_fraction_of_holdout,
            random_state=config.RandomSeed + 1,
            stratify=labels[holdout_indices],
        )
    except ValueError as exc:
        raise ValueError(
            "The dataset is too small for the requested stratified "
            "train/validation/test fractions. Add samples or increase "
            "ValidSplit/TestSplit."
        ) from exc
    return (
        [records[index] for index in train_indices],
        [records[index] for index in validation_indices],
        [records[index] for index in test_indices],
    )


def _split_groups(records: list[SampleRecord], class_names: list[str], config):
    group_counts_by_class = {}
    for class_index, class_name in enumerate(class_names):
        group_count = len({
            record.group_id for record in records
            if record.label == class_index
        })
        group_counts_by_class[class_name] = group_count
        if group_count < 3:
            raise ValueError(
                f"Class '{class_name}' has {group_count} group(s). "
                "Group split requires at least 3 independent groups per class."
            )

    indices = np.arange(len(records))
    labels = np.asarray([record.label for record in records])
    groups = np.asarray([record.group_id for record in records])
    holdout_fraction = float(config.ValidSplit) + float(config.TestSplit)
    test_fraction_of_holdout = float(config.TestSplit) / holdout_fraction
    target_fractions = np.asarray([
        1.0 - holdout_fraction,
        float(config.ValidSplit),
        float(config.TestSplit),
    ])
    best = None
    best_score = float("inf")

    # GroupShuffleSplit has no stratification option. Search deterministic
    # candidates and keep the one closest to the requested total and per-class
    # proportions while preserving group integrity globally.
    for attempt in range(256):
        seed = int(config.RandomSeed) + attempt
        outer = GroupShuffleSplit(
            n_splits=1,
            test_size=holdout_fraction,
            random_state=seed,
        )
        try:
            train_pos, holdout_pos = next(
                outer.split(indices, labels, groups)
            )
            inner = GroupShuffleSplit(
                n_splits=1,
                test_size=test_fraction_of_holdout,
                random_state=seed + 100003,
            )
            validation_rel, test_rel = next(
                inner.split(
                    holdout_pos,
                    labels[holdout_pos],
                    groups[holdout_pos],
                )
            )
        except ValueError:
            continue

        candidate = (
            indices[train_pos],
            holdout_pos[validation_rel],
            holdout_pos[test_rel],
        )
        if any(
            set(labels[part]) != set(range(len(class_names)))
            for part in candidate
        ):
            continue

        actual_fractions = np.asarray(
            [len(part) / len(records) for part in candidate]
        )
        score = float(np.abs(actual_fractions - target_fractions).sum())
        for class_index in range(len(class_names)):
            class_total = max(1, int(np.sum(labels == class_index)))
            class_fractions = np.asarray([
                int(np.sum(labels[part] == class_index)) / class_total
                for part in candidate
            ])
            score += float(
                np.abs(class_fractions - target_fractions).sum()
            )
        if score < best_score:
            best = candidate
            best_score = score
            if score < 1e-12:
                break

    if best is None:
        detail = ", ".join(
            f"{name}={count}"
            for name, count in sorted(group_counts_by_class.items())
        )
        raise ValueError(
            "Could not create leakage-free group train/validation/test splits "
            "that contain every class. Add independent groups or adjust "
            f"ValidSplit/TestSplit. Groups per class: {detail}."
        )
    return tuple(
        [records[int(index)] for index in part] for part in best
    )


def split_samples(records: list[SampleRecord], class_names: list[str], config):
    if str(config.SplitMode).strip().lower() == "group":
        splits = _split_groups(records, class_names, config)
    else:
        splits = _split_random(records, config)

    for split_name, split_records in zip(
        ("train", "validation", "test"), splits
    ):
        present = {record.label for record in split_records}
        missing = [
            class_names[index]
            for index in range(len(class_names))
            if index not in present
        ]
        if missing:
            raise ValueError(
                f"{split_name} split is missing classes: {', '.join(missing)}"
            )

    if str(config.SplitMode).strip().lower() == "group":
        train_groups = {record.group_id for record in splits[0]}
        validation_groups = {record.group_id for record in splits[1]}
        test_groups = {record.group_id for record in splits[2]}
        if (
            train_groups & validation_groups
            or train_groups & test_groups
            or validation_groups & test_groups
        ):
            raise RuntimeError("Group leakage detected between data splits.")
    return splits


def _validate_split_classes(
    splits: tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]],
    class_names: list[str],
) -> None:
    for split_name, split_records in zip(
        ("train", "validation", "test"), splits
    ):
        present = {record.label for record in split_records}
        missing = [
            class_names[index]
            for index in range(len(class_names))
            if index not in present
        ]
        if missing:
            raise ValueError(
                f"{split_name} split is missing classes: {', '.join(missing)}"
            )


def _split_single_holdout(
    records: list[SampleRecord],
    class_names: list[str],
    fraction: float,
    holdout_name: str,
    seed: int,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    counts = {
        class_name: sum(record.class_name == class_name for record in records)
        for class_name in class_names
    }
    too_small = {name: count for name, count in counts.items() if count < 2}
    if too_small:
        detail = ", ".join(
            f"{name}={count}" for name, count in sorted(too_small.items())
        )
        raise ValueError(
            f"Creating the {holdout_name} split requires at least 2 images per "
            f"class; insufficient classes: {detail}."
        )
    indices = np.arange(len(records))
    labels = np.asarray([record.label for record in records])
    try:
        train_indices, holdout_indices = train_test_split(
            indices,
            test_size=fraction,
            random_state=seed,
            stratify=labels,
        )
    except ValueError as exc:
        raise ValueError(
            f"Could not create the requested {holdout_name} split. Add more "
            "samples per class or increase the split percentage."
        ) from exc
    return (
        [records[int(index)] for index in train_indices],
        [records[int(index)] for index in holdout_indices],
    )


def _external_splits(
    samples_root: Path,
    main_records: list[SampleRecord],
    class_names: list[str],
    config,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    use_validation = bool(config.UseValidationPath)
    use_test = bool(config.UseTestPath)
    if not use_validation and not use_test:
        return _split_random(main_records, config)

    main_root = samples_root.resolve()
    validation_root = (
        _samples_directory(config.ValidationPath, "Validation")
        if use_validation
        else None
    )
    test_root = (
        _samples_directory(config.TestPath, "Test")
        if use_test
        else None
    )
    for role, external_root in (
        ("Validation", validation_root),
        ("Test", test_root),
    ):
        if external_root is not None and external_root.resolve() == main_root:
            raise ValueError(
                f"{role} path points to the main training SAMPLES folder. "
                "Choose a separate external dataset to prevent leakage."
            )

    if use_validation and use_test:
        if validation_root.resolve() == test_root.resolve():
            external_records, _ = collect_samples(
                validation_root,
                config,
                expected_class_names=class_names,
                source_name="external_validation_test",
            )
            validation_records, test_records = _split_single_holdout(
                external_records,
                class_names,
                0.5,
                "external validation/test",
                config.RandomSeed + 200003,
            )
        else:
            validation_records, _ = collect_samples(
                validation_root,
                config,
                expected_class_names=class_names,
                source_name="external_validation",
            )
            test_records, _ = collect_samples(
                test_root,
                config,
                expected_class_names=class_names,
                source_name="external_test",
            )
        splits = (list(main_records), validation_records, test_records)
    elif use_validation:
        validation_records, _ = collect_samples(
            validation_root,
            config,
            expected_class_names=class_names,
            source_name="external_validation",
        )
        train_records, test_records = _split_single_holdout(
            main_records,
            class_names,
            float(config.TestSplit),
            "internal test",
            config.RandomSeed + 1,
        )
        splits = (train_records, validation_records, test_records)
    else:
        test_records, _ = collect_samples(
            test_root,
            config,
            expected_class_names=class_names,
            source_name="external_test",
        )
        train_records, validation_records = _split_single_holdout(
            main_records,
            class_names,
            float(config.ValidSplit),
            "internal validation",
            config.RandomSeed,
        )
        splits = (train_records, validation_records, test_records)

    _validate_split_classes(splits, class_names)
    return splits


def write_split_manifest(
    run_directory: Path,
    splits: tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]],
    config,
) -> str:
    rows = []
    dataset_digest = hashlib.sha256()
    all_records = sorted(
        (record for split_records in splits for record in split_records),
        key=lambda item: item.relative_path.casefold(),
    )
    file_hashes = {}
    for record in all_records:
        file_hash = _file_sha256(record.path)
        file_hashes[record.relative_path] = file_hash
        dataset_digest.update(record.relative_path.encode("utf-8"))
        dataset_digest.update(file_hash.encode("ascii"))
    for split_name, split_records in zip(
        ("train", "validation", "test"), splits
    ):
        for record in sorted(split_records, key=lambda item: item.relative_path.casefold()):
            file_hash = file_hashes[record.relative_path]
            rows.append(
                {
                    "split": split_name,
                    "source": record.source,
                    "class": record.class_name,
                    "label": record.label,
                    "group_id": record.group_id,
                    "relative_path": record.relative_path,
                    "sha256": file_hash,
                }
            )

    dataset_hash = dataset_digest.hexdigest()
    payload = {
        "split_mode": config.SplitMode,
        "validation_split": config.ValidSplit,
        "test_split": config.TestSplit,
        "use_validation_path": bool(
            getattr(config, "UseValidationPath", False)
        ),
        "validation_path": str(getattr(config, "ValidationPath", "")),
        "use_test_path": bool(getattr(config, "UseTestPath", False)),
        "test_path": str(getattr(config, "TestPath", "")),
        "shared_validation_test_path": bool(
            getattr(config, "UseSharedValidationTestPath", False)
        ),
        "random_seed": config.RandomSeed,
        "dataset_sha256": dataset_hash,
        "samples": rows,
    }
    (run_directory / "split_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (run_directory / "split_manifest.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dataset_hash


def _decode_image(
    path,
    label,
    image_size: int,
    channels: int,
    class_count: int,
    raw_pixels: bool = False,
):
    content = tf.io.read_file(path)
    image = tf.io.decode_image(
        content, channels=channels, expand_animations=False
    )
    image.set_shape([None, None, channels])
    image = tf.image.resize(
        image, [image_size, image_size], method="bilinear", antialias=True
    )
    image = tf.cast(image, tf.float32)
    if raw_pixels:
        image = tf.clip_by_value(image, 0.0, 255.0)
    else:
        # Canonical preprocessing contract for the modern architectures.
        image = tf.clip_by_value(image / 255.0, 0.0, 1.0)
    return image, tf.one_hot(label, class_count, dtype=tf.float32)


def _augment(index, item, seed: int, rgb: bool, raw_pixels: bool = False):
    image, label = item
    if raw_pixels:
        image = image / 255.0
    base_seed = tf.stack(
        [tf.cast(seed, tf.int32), tf.cast(index % 2147483647, tf.int32)]
    )
    seeds = tf.random.experimental.stateless_split(base_seed, 6)
    image = tf.image.stateless_random_flip_left_right(image, seeds[0])
    image = tf.image.stateless_random_flip_up_down(image, seeds[1])
    image = tf.image.stateless_random_brightness(image, 0.15, seeds[2])
    image = tf.image.stateless_random_contrast(image, 0.85, 1.15, seeds[3])
    if rgb:
        image = tf.image.stateless_random_saturation(image, 0.85, 1.15, seeds[4])
        image = tf.image.stateless_random_hue(image, 0.04, seeds[5])
    image = tf.clip_by_value(image, 0.0, 1.0)
    if raw_pixels:
        image = image * 255.0
    return image, label


def _make_dataset(
    records: list[SampleRecord],
    config,
    batch_size: int,
    training: bool,
    class_count: int,
) -> tf.data.Dataset:
    paths = [str(record.path) for record in records]
    labels = [record.label for record in records]
    channels = 3 if config.Colour == "RGB" else 1
    raw_pixels = str(getattr(config, "ChooseModeMl", "")).strip().lower() in {
        "modelbeans", "resfast64"
    }
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)
    if training:
        dataset = dataset.shuffle(
            len(records),
            seed=config.RandomSeed,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.map(
        lambda path, label: _decode_image(
            path, label, config.ImgDim, channels, class_count, raw_pixels
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    if training:
        dataset = dataset.enumerate().map(
            lambda index, item: _augment(
                index, item, config.RandomSeed, config.Colour == "RGB", raw_pixels
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def prepare_data(samples_root: str | Path, config, run_directory: Path) -> DataBundle:
    samples_root = Path(samples_root).resolve()
    records, class_names = collect_samples(samples_root, config)
    if str(config.SplitMode).strip().lower() == "external_paths":
        splits = _external_splits(
            samples_root, records, class_names, config
        )
    else:
        splits = split_samples(records, class_names, config)
    dataset_hash = write_split_manifest(run_directory, splits, config)
    # BatchSize is an explicit operator setting. Do not silently replace it
    # with a hidden profile limit: the value shown in the UI must be the value
    # used by the training dataset.
    batch_size = config.BatchSize
    train_records, validation_records, test_records = splits
    class_weights = None
    if config.ClassWeightMode == "auto":
        labels = np.asarray([record.label for record in train_records])
        classes = np.arange(len(class_names))
        weights = compute_class_weight("balanced", classes=classes, y=labels)
        class_weights = {
            int(class_index): float(weight)
            for class_index, weight in zip(classes, weights)
        }
    summary = {
        "dataset_sha256": dataset_hash,
        "effective_batch_size": batch_size,
        "class_names": class_names,
        "class_weights": class_weights,
        "splits": {},
    }
    for split_name, split_records in zip(
        ("train", "validation", "test"),
        (train_records, validation_records, test_records),
    ):
        summary["splits"][split_name] = {
            "samples": len(split_records),
            "groups": len({record.group_id for record in split_records}),
            "class_samples": {
                class_name: sum(
                    record.class_name == class_name
                    for record in split_records
                )
                for class_name in class_names
            },
        }
    (run_directory / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return DataBundle(
        train_dataset=_make_dataset(
            train_records,
            config,
            batch_size,
            training=True,
            class_count=len(class_names),
        ),
        validation_dataset=_make_dataset(
            validation_records,
            config,
            batch_size,
            training=False,
            class_count=len(class_names),
        ),
        test_dataset=_make_dataset(
            test_records,
            config,
            batch_size,
            training=False,
            class_count=len(class_names),
        ),
        class_names=class_names,
        train_records=train_records,
        validation_records=validation_records,
        test_records=test_records,
        class_weights=class_weights,
        effective_batch_size=batch_size,
        dataset_hash=dataset_hash,
    )


def save_history(history, run_directory: Path) -> None:
    serializable = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    (run_directory / "history.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _class_aware_figure_size(
    class_names: list[str],
    *,
    base_width: float,
    base_height: float,
    cell_size: float = 0.42,
) -> tuple[float, float]:
    """Return a proportional figure size, growing only after overflow.

    The original report sizes are deliberately kept for normal taxonomies.
    Only classes beyond the capacity of that base canvas add space, and both
    dimensions grow by the same factor so a table does not become a flat
    strip.
    """
    count = max(1, len(class_names))
    base_capacity = 15
    if count <= base_capacity:
        return base_width, base_height
    width = base_width + (count - base_capacity) * min(cell_size, 0.30)
    scale = width / base_width
    return width, base_height * scale


def _class_aware_tick_font(class_count: int) -> float:
    return max(5.0, min(10.0, 11.0 - max(0, class_count - 15) * 0.08))


def _class_bar_figure_size(
    class_count: int,
    *,
    base_width: float,
    base_height: float,
) -> tuple[float, float]:
    """Size horizontal class charts by rows, only after the base fits."""
    count = max(1, class_count)
    if count <= 15:
        return base_width, base_height
    return base_width, base_height + (count - 15) * 0.32


def _save_report_plots(
    output_directory: Path,
    class_names: list[str],
    report: dict,
    matrix: np.ndarray,
    true_labels: np.ndarray,
    predictions: np.ndarray,
    confidences: np.ndarray,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)

    def draw_matrix(
        values,
        title,
        file_name,
        value_format,
        base_width=8.0,
        stretch_cells=False,
    ):
        figure, axis = plt.subplots(
            figsize=_class_aware_figure_size(
                class_names,
                base_width=base_width,
                base_height=7.0,
            )
        )
        image = axis.imshow(values, cmap="Blues", vmin=0)
        if stretch_cells:
            axis.set_aspect("auto")
        figure.colorbar(image, ax=axis)
        axis.set_xticks(
            range(len(class_names)), class_names, rotation=35, ha="right"
        )
        axis.set_yticks(range(len(class_names)), class_names)
        tick_font = _class_aware_tick_font(len(class_names))
        axis.tick_params(axis="both", labelsize=tick_font)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_title(title)
        threshold = float(np.max(values)) * 0.55 if values.size else 0
        value_font = max(5.0, min(9.0, 10.0 - max(0, len(class_names) - 15) * 0.08))
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                label = value_format(value)
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                    fontweight="bold",
                    fontsize=value_font,
                )
        figure.tight_layout(pad=1.2)
        figure.savefig(output_directory / file_name, dpi=160, bbox_inches="tight")
        plt.close(figure)

    draw_matrix(
        matrix,
        "Independent test — confusion matrix (sample count)",
        "confusion_matrix.png",
        lambda value: str(int(value)),
        base_width=14.0,
        stretch_cells=True,
    )
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )
    draw_matrix(
        normalized,
        "Independent test — recall by actual class",
        "confusion_matrix_percent.png",
        lambda value: (
            "0%"
            if float(value) == 0
            else f"{float(value) * 100:.1f}%"
        ),
        base_width=14.0,
        stretch_cells=True,
    )

    metric_names = ("precision", "recall", "f1-score")
    positions = np.arange(len(class_names))
    figure, axis = plt.subplots(
        figsize=_class_bar_figure_size(
            len(class_names),
            base_width=10.0,
            base_height=6.0,
        )
    )
    colors = ("#2563eb", "#16a34a", "#dc2626")
    bar_height = 0.24
    value_font = max(5.0, min(9.0, 10.0 - max(0, len(class_names) - 15) * 0.08))
    # Horizontal rows keep long class names readable and avoid overlapping
    # labels when the taxonomy grows.
    for metric_index, (metric_name, color) in enumerate(
        zip(metric_names, colors)
    ):
        values = [
            float(report[class_name][metric_name])
            for class_name in class_names
        ]
        bars = axis.barh(
            positions + (metric_index - 1) * bar_height,
            values,
            height=bar_height,
            label=metric_name.replace("-", " ").title(),
            color=color,
        )
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=value_font)
    axis.set_yticks(positions, class_names)
    axis.tick_params(axis="y", labelsize=_class_aware_tick_font(len(class_names)))
    axis.invert_yaxis()
    axis.set_xlim(0, 1.12)
    axis.set_xlabel("Score (0–1)")
    axis.set_title("Independent test — quality for each class")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figure.tight_layout(pad=1.2, rect=(0, 0, 0.86, 1))
    figure.savefig(
        output_directory / "class_metrics.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)

    actual_counts = np.bincount(
        true_labels, minlength=len(class_names)
    )
    predicted_counts = np.bincount(
        predictions, minlength=len(class_names)
    )
    figure, axis = plt.subplots(
        figsize=_class_bar_figure_size(
            len(class_names),
            base_width=10.0,
            base_height=6.0,
        )
    )
    bar_height = 0.36
    actual_bars = axis.barh(
        positions - bar_height / 2,
        actual_counts,
        height=bar_height,
        label="Actual samples",
        color="#2563eb",
    )
    predicted_bars = axis.barh(
        positions + bar_height / 2,
        predicted_counts,
        height=bar_height,
        label="Model predictions",
        color="#f97316",
    )
    value_font = max(5.0, min(9.0, 10.0 - max(0, len(class_names) - 15) * 0.08))
    axis.bar_label(actual_bars, padding=3, fontsize=value_font)
    axis.bar_label(predicted_bars, padding=3, fontsize=value_font)
    axis.set_yticks(positions, class_names)
    axis.tick_params(axis="y", labelsize=_class_aware_tick_font(len(class_names)))
    axis.invert_yaxis()
    axis.set_xlabel("Number of samples")
    axis.set_title("Independent test — actual vs predicted classes")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figure.tight_layout(pad=1.2, rect=(0, 0, 0.86, 1))
    figure.savefig(
        output_directory / "class_distribution.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)

    correct_mask = predictions == true_labels
    figure, axis = plt.subplots(figsize=(10, 6))
    bins = np.linspace(0, 1, 21)
    if np.any(correct_mask):
        axis.hist(
            confidences[correct_mask],
            bins=bins,
            alpha=0.7,
            label=f"Correct ({int(np.sum(correct_mask))})",
            color="#16a34a",
        )
    if np.any(~correct_mask):
        axis.hist(
            confidences[~correct_mask],
            bins=bins,
            alpha=0.7,
            label=f"Incorrect ({int(np.sum(~correct_mask))})",
            color="#dc2626",
        )
    axis.set_xlim(0, 1)
    axis.set_xlabel("Model confidence")
    axis.set_ylabel("Number of samples")
    axis.set_title("Independent test — prediction confidence")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "confidence_distribution.png", dpi=160)
    plt.close(figure)


def regenerate_report_plots_from_files(output_directory: str | Path) -> None:
    output_directory = Path(output_directory)
    payload = json.loads(
        (output_directory / "classification_report.json").read_text(
            encoding="utf-8"
        )
    )
    class_names = [
        name
        for name, values in payload["report"].items()
        if isinstance(values, dict) and name not in {"macro avg", "weighted avg"}
    ]
    label_by_name = {
        class_name: index for index, class_name in enumerate(class_names)
    }
    true_labels = []
    predictions = []
    confidences = []
    with (output_directory / "test_predictions.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as stream:
        for row in csv.DictReader(stream):
            true_labels.append(label_by_name[row["actual"]])
            predictions.append(label_by_name[row["predicted"]])
            confidences.append(float(row["confidence"]))
    _save_report_plots(
        output_directory,
        class_names,
        payload["report"],
        np.asarray(payload["confusion_matrix"], dtype=int),
        np.asarray(true_labels, dtype=int),
        np.asarray(predictions, dtype=int),
        np.asarray(confidences, dtype=float),
    )


def save_embedding_analysis(
    model,
    data: DataBundle,
    run_directory: Path,
    model_root: str | Path,
) -> dict:
    feature_layer = None
    for layer_name in ("features", "fast_features"):
        try:
            feature_layer = model.get_layer(layer_name)
            break
        except ValueError:
            continue
    if feature_layer is None:
        raise ValueError("The classifier has no supported feature layer.")

    embedding_model = tf.keras.Model(
        inputs=model.input,
        outputs=feature_layer.output,
        name=f"{model.name}_embedding",
    )
    analyzer = EmbeddingAnalyzer(
        embedding_model,
        class_names=data.class_names,
    )
    embeddings = analyzer.compute_embeddings_from_dataset(data.test_dataset)
    report_directory = Path(model_root) / "feature_analysis"
    analyzer.generate_comprehensive_report(str(report_directory))
    clustering = analyzer.analyze_clustering_quality()
    metadata = {
        "source": "independent_test",
        "samples": int(len(embeddings)),
        "embedding_dimensions": int(embeddings.shape[1]),
        "dataset_sha256": data.dataset_hash,
        **clustering,
    }
    (report_directory / "embedding_metrics.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run_report_directory = run_directory / "feature_analysis"
    if run_report_directory.exists():
        shutil.rmtree(run_report_directory)
    shutil.copytree(report_directory, run_report_directory)
    return metadata


def save_classification_report(
    model,
    data: DataBundle,
    run_directory: Path,
    model_root: str | Path,
) -> dict:
    probabilities = np.asarray(model.predict(data.test_dataset, verbose=0))
    predictions = probabilities.argmax(axis=1)
    true_labels = np.asarray([record.label for record in data.test_records])
    if len(predictions) != len(true_labels):
        raise RuntimeError("Prediction count does not match the test manifest.")

    report = classification_report(
        true_labels,
        predictions,
        labels=list(range(len(data.class_names))),
        target_names=data.class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=list(range(len(data.class_names))),
    )
    summary = {
        "source": "independent_test",
        "count": int(len(true_labels)),
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(true_labels, predictions)
        ),
        "dataset_sha256": data.dataset_hash,
        "report": report,
        "confusion_matrix": matrix.tolist(),
    }

    output_directories = [
        run_directory,
        Path(model_root) / "classification_report",
    ]
    for output_directory in output_directories:
        output_directory.mkdir(parents=True, exist_ok=True)
        (output_directory / "classification_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (output_directory / "classification_report.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["class", "precision", "recall", "f1-score", "support"]
            )
            for class_name in data.class_names:
                values = report[class_name]
                writer.writerow(
                    [
                        class_name,
                        values["precision"],
                        values["recall"],
                        values["f1-score"],
                        values["support"],
                    ]
                )
            writer.writerow(["accuracy", summary["accuracy"], "", "", len(true_labels)])
            writer.writerow(
                [
                    "balanced_accuracy",
                    summary["balanced_accuracy"],
                    "",
                    "",
                    len(true_labels),
                ]
            )
        with (output_directory / "confusion_matrix.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual/predicted", *data.class_names])
            for class_name, row in zip(data.class_names, matrix):
                writer.writerow([class_name, *[int(value) for value in row]])

        with (output_directory / "test_predictions.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["relative_path", "actual", "predicted", "confidence", "correct"]
            )
            for record, predicted, scores in zip(
                data.test_records, predictions, probabilities
            ):
                writer.writerow(
                    [
                        record.relative_path,
                        record.class_name,
                        data.class_names[int(predicted)],
                        float(np.max(scores)),
                        int(record.label == int(predicted)),
                    ]
                )
        _save_report_plots(
            output_directory,
            data.class_names,
            report,
            matrix,
            true_labels,
            predictions,
            np.max(probabilities, axis=1),
        )
    return summary


def copy_run_artifacts(
    model_root: str | Path,
    run_directory: Path,
    keras_path: str | Path | None = None,
    h5_path: str | Path | None = None,
) -> None:
    root = Path(model_root)
    named_sources = {
        "model.keras": Path(keras_path) if keras_path else root / "model.keras",
        "model.h5": Path(h5_path) if h5_path else root / "model.h5",
    }
    for target_name, source in named_sources.items():
        if source.is_file():
            shutil.copy2(source, run_directory / target_name)
    for name in ("model.onnx", "Labels.txt", "Settings.txt"):
        source = root / name
        if source.is_file():
            shutil.copy2(source, run_directory / name)
