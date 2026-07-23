from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import TenserflowML
import professional_training


def _settings(**overrides):
    values = {
        "Epochs": 1,
        "BatchSize": 2,
        "MaxBatchSize": 2,
        "ImgDim": 16,
        "SplitMode": "group",
        "ValidSplit": 0.25,
        "TestSplit": 0.25,
        "GroupSource": "parent_folder",
        "GroupRegex": r"^(?P<group>.+?)_frame_\d+$",
        "RandomSeed": 123,
        "ClassWeightMode": "auto",
        "Colour": "RGB",
        "ChooseModeMl": "FastCNN",
        "Device": "B1S2",
        "LearningRate": 0.001,
        "WeightDecay": 0.0001,
        "DropoutRate1": 0.1,
        "DropoutRate2": 0.2,
        "DropoutRate3": 0.3,
        "L2Regularization": 0.0001,
        "MonitorMetric": "val_loss",
        "EarlyStoppingPatience": 2,
        "ReduceLRPatience": 1,
        "ReduceLRFactor": 0.5,
        "SaveBestOnly": True,
        "RestoreBestWeights": True,
    }
    values.update(overrides)
    return values


def _create_group_dataset(root: Path) -> None:
    for class_index, class_name in enumerate(("Good", "Bad")):
        for group_index in range(4):
            group = root / "SAMPLES" / class_name / f"batch_{group_index:02d}"
            group.mkdir(parents=True, exist_ok=True)
            for frame_index in range(2):
                value = 30 + class_index * 170 + group_index * 3 + frame_index
                pixels = np.full((20, 20, 3), value, dtype=np.uint8)
                Image.fromarray(pixels, "RGB").save(
                    group / f"frame_{frame_index:02d}.png"
                )


def _create_flat_dataset(root: Path) -> None:
    for class_index, class_name in enumerate(("Good", "Bad")):
        class_directory = root / "SAMPLES" / class_name
        class_directory.mkdir(parents=True, exist_ok=True)
        for image_index in range(12):
            value = 20 + class_index * 180 + image_index
            pixels = np.full((20, 20, 3), value, dtype=np.uint8)
            Image.fromarray(pixels, "RGB").save(
                class_directory / f"Blob{image_index:04d}.bmp"
            )


class ProfessionalTrainingTests(unittest.TestCase):
    def test_stratified_random_allows_same_filenames_in_different_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_flat_dataset(root)
            config = TenserflowML.Config(
                _settings(
                    SplitMode="stratified_random",
                    ValidSplit=0.2,
                    TestSplit=0.2,
                )
            )
            records, class_names = professional_training.collect_samples(
                root / "SAMPLES", config
            )
            train, validation, test = professional_training.split_samples(
                records, class_names, config
            )

            self.assertEqual(len(train) + len(validation) + len(test), 24)
            for split in (train, validation, test):
                self.assertEqual(
                    {record.class_name for record in split},
                    {"Good", "Bad"},
                )

    def test_group_mode_accepts_flat_dataset_without_renaming_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_flat_dataset(root)
            before = sorted(
                path.relative_to(root / "SAMPLES").as_posix()
                for path in (root / "SAMPLES").rglob("*.bmp")
            )
            config = TenserflowML.Config(
                _settings(ValidSplit=0.2, TestSplit=0.2)
            )
            run = professional_training.create_run_directory(root, config)
            data = professional_training.prepare_data(
                root / "SAMPLES", config, run
            )
            after = sorted(
                path.relative_to(root / "SAMPLES").as_posix()
                for path in (root / "SAMPLES").rglob("*.bmp")
            )

            self.assertEqual(before, after)
            self.assertEqual(
                len(data.train_records)
                + len(data.validation_records)
                + len(data.test_records),
                24,
            )
            self.assertTrue(
                all(record.group_id.startswith("flat:") for record in (
                    data.train_records
                    + data.validation_records
                    + data.test_records
                ))
            )

    def test_group_split_has_no_leakage_and_single_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_group_dataset(root)
            config = TenserflowML.Config(_settings())
            run = professional_training.create_run_directory(root, config)
            data = professional_training.prepare_data(
                root / "SAMPLES", config, run
            )

            split_groups = [
                {record.group_id for record in records}
                for records in (
                    data.train_records,
                    data.validation_records,
                    data.test_records,
                )
            ]
            self.assertTrue(split_groups[0].isdisjoint(split_groups[1]))
            self.assertTrue(split_groups[0].isdisjoint(split_groups[2]))
            self.assertTrue(split_groups[1].isdisjoint(split_groups[2]))

            images, _ = next(iter(data.validation_dataset))
            self.assertGreaterEqual(float(np.min(images.numpy())), 0.0)
            self.assertLessEqual(float(np.max(images.numpy())), 1.0)
            self.assertGreater(float(np.max(images.numpy())), 0.1)

            manifest = json.loads(
                (run / "split_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["split_mode"], "group")
            self.assertEqual(len(manifest["samples"]), 16)

            second_run = professional_training.create_run_directory(root, config)
            professional_training.prepare_data(
                root / "SAMPLES", config, second_run
            )
            second_manifest = json.loads(
                (second_run / "split_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest, second_manifest)

    def test_architecture_modes_are_distinct_and_have_no_rescaling_layer(self):
        models = {}
        for mode in ("FastCNN", "BalancedCNN", "ComplexCNN"):
            config = TenserflowML.Config(_settings(ChooseModeMl=mode))
            models[mode] = TenserflowML.model_factory_by_mode(config)(2, config)

        counts = {name: model.count_params() for name, model in models.items()}
        self.assertLess(counts["FastCNN"], counts["BalancedCNN"])
        self.assertLess(counts["BalancedCNN"], counts["ComplexCNN"])
        for model in models.values():
            self.assertFalse(
                any(layer.__class__.__name__ == "Rescaling" for layer in model.layers)
            )

    def test_validation_rejects_unsafe_settings(self):
        with self.assertRaisesRegex(ValueError, "ReduceLRPatience"):
            TenserflowML.Config(
                _settings(EarlyStoppingPatience=2, ReduceLRPatience=2)
            )
        with self.assertRaisesRegex(ValueError, "ValidSplit"):
            TenserflowML.Config(_settings(ValidSplit=0.8, TestSplit=0.2))

    def test_one_epoch_creates_independent_report_and_run_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_group_dataset(root)
            config = TenserflowML.Config(_settings())
            history = TenserflowML.Fit(root, config)

            run = Path(history.run_directory)
            self.assertEqual(run.parent.name, "training_runs")
            self.assertTrue((run / "split_manifest.csv").is_file())
            self.assertTrue((run / "classification_report.json").is_file())
            self.assertTrue((run / "status.json").is_file())
            self.assertTrue(
                (root / "classification_report" / "confusion_matrix.png").is_file()
            )
            for report_name in (
                "confusion_matrix_percent.png",
                "class_metrics.png",
                "class_distribution.png",
                "confidence_distribution.png",
            ):
                self.assertTrue(
                    (root / "classification_report" / report_name).is_file()
                )
            for report_name in (
                "embedding_distribution.png",
                "class_counts.png",
                "class_intra_distance.png",
                "inter_class_distance.png",
                "similarity_heatmap.png",
                "class_similarity_heatmap.png",
                "embedding_metrics.json",
            ):
                self.assertTrue(
                    (root / "feature_analysis" / report_name).is_file()
                )
            self.assertTrue((root / "model.onnx").is_file())
            exported = onnx.load(root / "model.onnx")
            self.assertEqual(
                exported.graph.input[0].type.tensor_type.elem_type,
                onnx.TensorProto.FLOAT,
            )
            self.assertEqual(
                exported.graph.output[0].type.tensor_type.elem_type,
                onnx.TensorProto.FLOAT16,
            )
            status = json.loads(
                (run / "status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["status"], "completed")


if __name__ == "__main__":
    unittest.main()
