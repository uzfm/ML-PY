from __future__ import annotations

import json
import inspect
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
from QT.train_model import ProgressCallback


def _settings(**overrides):
    values = {
        "Epochs": 1,
        "BatchSize": 2,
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

    def test_external_validation_and_test_use_all_main_samples_for_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "model"
            validation_root = root / "validation"
            test_root = root / "test"
            for dataset_root in (model_root, validation_root, test_root):
                _create_flat_dataset(dataset_root)
            config = TenserflowML.Config(
                _settings(
                    SplitMode="external_paths",
                    UseValidationPath=True,
                    ValidationPath=str(validation_root),
                    UseTestPath=True,
                    TestPath=str(test_root),
                )
            )
            run = professional_training.create_run_directory(model_root, config)
            data = professional_training.prepare_data(
                model_root / "SAMPLES", config, run
            )

            self.assertEqual(len(data.train_records), 24)
            self.assertEqual(len(data.validation_records), 24)
            self.assertEqual(len(data.test_records), 24)
            self.assertEqual({item.source for item in data.train_records}, {"main"})
            self.assertEqual(
                {item.source for item in data.validation_records},
                {"external_validation"},
            )
            self.assertEqual(
                {item.source for item in data.test_records},
                {"external_test"},
            )

    def test_one_external_path_keeps_other_holdout_internal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "model"
            validation_root = root / "validation"
            _create_flat_dataset(model_root)
            _create_flat_dataset(validation_root)
            config = TenserflowML.Config(
                _settings(
                    SplitMode="external_paths",
                    ValidSplit=0.25,
                    UseValidationPath=True,
                    ValidationPath=str(validation_root),
                )
            )
            run = professional_training.create_run_directory(model_root, config)
            data = professional_training.prepare_data(
                model_root / "SAMPLES", config, run
            )

            self.assertEqual(len(data.train_records), 18)
            self.assertEqual(len(data.validation_records), 24)
            self.assertEqual(len(data.test_records), 6)
            self.assertEqual({item.source for item in data.test_records}, {"main"})

    def test_shared_external_path_is_split_half_for_validation_and_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "model"
            external_root = root / "external"
            _create_flat_dataset(model_root)
            _create_flat_dataset(external_root)
            config = TenserflowML.Config(
                _settings(
                    SplitMode="external_paths",
                    UseSharedValidationTestPath=True,
                    ValidationPath=str(external_root),
                )
            )
            run = professional_training.create_run_directory(model_root, config)
            data = professional_training.prepare_data(
                model_root / "SAMPLES", config, run
            )

            self.assertEqual(len(data.train_records), 24)
            self.assertEqual(len(data.validation_records), 12)
            self.assertEqual(len(data.test_records), 12)
            validation_paths = {item.path for item in data.validation_records}
            test_paths = {item.path for item in data.test_records}
            self.assertTrue(validation_paths.isdisjoint(test_paths))
            for records in (data.validation_records, data.test_records):
                self.assertEqual(
                    {item.class_name for item in records}, {"Good", "Bad"}
                )

    def test_identical_external_paths_split_half_without_shared_checkbox(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "model"
            external_root = root / "external"
            _create_flat_dataset(model_root)
            _create_flat_dataset(external_root)
            config = TenserflowML.Config(
                _settings(
                    SplitMode="external_paths",
                    UseValidationPath=True,
                    ValidationPath=str(external_root),
                    UseTestPath=True,
                    TestPath=str(external_root),
                )
            )
            run = professional_training.create_run_directory(model_root, config)
            data = professional_training.prepare_data(
                model_root / "SAMPLES", config, run
            )

            self.assertEqual(len(data.train_records), 24)
            self.assertEqual(len(data.validation_records), 12)
            self.assertEqual(len(data.test_records), 12)

    def test_external_mode_without_checkboxes_uses_standard_internal_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_flat_dataset(root)
            config = TenserflowML.Config(
                _settings(
                    SplitMode="external_paths",
                    ValidSplit=0.25,
                    UseValidationPath=False,
                    UseTestPath=False,
                )
            )
            run = professional_training.create_run_directory(root, config)
            data = professional_training.prepare_data(
                root / "SAMPLES", config, run
            )

            self.assertEqual(len(data.train_records), 12)
            self.assertEqual(len(data.validation_records), 6)
            self.assertEqual(len(data.test_records), 6)
            self.assertEqual(
                {item.source for item in (
                    data.train_records + data.validation_records + data.test_records
                )},
                {"main"},
            )

    def test_external_dataset_must_match_training_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "model"
            external_root = root / "external"
            _create_flat_dataset(model_root)
            _create_flat_dataset(external_root)
            (external_root / "SAMPLES" / "Bad").rename(
                external_root / "SAMPLES" / "Unknown"
            )
            config = TenserflowML.Config(
                _settings(
                    SplitMode="external_paths",
                    UseTestPath=True,
                    TestPath=str(external_root),
                )
            )
            run = professional_training.create_run_directory(model_root, config)
            with self.assertRaisesRegex(ValueError, "must exactly match"):
                professional_training.prepare_data(
                    model_root / "SAMPLES", config, run
                )

    def test_test_split_is_always_synchronized_with_validation_split(self):
        config = TenserflowML.Config(
            _settings(ValidSplit=0.2, TestSplit=0.35)
        )
        self.assertEqual(config.ValidSplit, 0.2)
        self.assertEqual(config.TestSplit, 0.2)

    def test_external_paths_complete_training_and_independent_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "model"
            validation_root = root / "validation"
            test_root = root / "test"
            for dataset_root in (model_root, validation_root, test_root):
                _create_flat_dataset(dataset_root)
            config = TenserflowML.Config(
                _settings(
                    Epochs=1,
                    SplitMode="external_paths",
                    UseValidationPath=True,
                    ValidationPath=str(validation_root),
                    UseTestPath=True,
                    TestPath=str(test_root),
                )
            )

            history = TenserflowML.Fit(model_root, config)
            run = Path(history.run_directory)
            manifest = json.loads(
                (run / "split_manifest.json").read_text(encoding="utf-8")
            )
            report = json.loads(
                (run / "classification_report.json").read_text(encoding="utf-8")
            )

            self.assertEqual(len(history.history["loss"]), 1)
            self.assertEqual(len(history.history["val_loss"]), 1)
            source_by_split = {
                split: {
                    row["source"]
                    for row in manifest["samples"]
                    if row["split"] == split
                }
                for split in ("train", "validation", "test")
            }
            self.assertEqual(source_by_split["train"], {"main"})
            self.assertEqual(
                source_by_split["validation"], {"external_validation"}
            )
            self.assertEqual(source_by_split["test"], {"external_test"})
            self.assertEqual(report["count"], 24)

    def test_requested_batch_size_is_used_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_flat_dataset(root)
            config = TenserflowML.Config(
                _settings(
                    BatchSize=5,
                    SplitMode="stratified_random",
                    ValidSplit=0.2,
                    TestSplit=0.2,
                )
            )
            run = professional_training.create_run_directory(root, config)
            data = professional_training.prepare_data(
                root / "SAMPLES", config, run
            )

            self.assertEqual(data.effective_batch_size, 5)
            images, _ = next(iter(data.train_dataset))
            self.assertEqual(int(images.shape[0]), 5)
            summary = json.loads(
                (run / "data_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["effective_batch_size"], 5)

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

    def test_efficientnet_b0_factory_model_and_input_contract(self):
        config = TenserflowML.Config(
            _settings(ChooseModeMl="EfficientNet-B0", ImgDim=32)
        )
        factory = TenserflowML.model_factory_by_mode(config)
        self.assertIs(factory, TenserflowML.ModelEfficientNetB0)
        self.assertEqual(
            TenserflowML.model_label_by_mode(config),
            "EfficientNet-B0",
        )
        model = factory(2, config)
        self.assertEqual(model.name, "efficientnet_b0_classifier")
        self.assertEqual(model.input_shape, (None, 32, 32, 3))
        self.assertEqual(model.output_shape, (None, 2))
        self.assertTrue(
            any(
                layer.name == "efficientnet_b0_backbone"
                for layer in model.layers
            )
        )
        self.assertEqual(model.get_layer("features").output_shape[-1], 1280)
        prediction = model(np.zeros((1, 32, 32, 3), dtype=np.float32))
        self.assertEqual(tuple(prediction.shape), (1, 2))
        self.assertAlmostEqual(float(np.sum(prediction.numpy())), 1.0, places=3)

    def test_standard_models_build_predict_and_expose_features(self):
        expected = {
            "MobileNetV4": (
                TenserflowML.ModelMobileNetV4,
                "mobilenet_v4_conv_small_classifier",
                1280,
            ),
            "ConvNeXt-Atto": (
                TenserflowML.ModelConvNeXtAtto,
                "convnext_atto_classifier",
                320,
            ),
            "EfficientNet-B0": (
                TenserflowML.ModelEfficientNetB0,
                "efficientnet_b0_classifier",
                1280,
            ),
            "ResNet18": (
                TenserflowML.ModelResNet18,
                "resnet18_classifier",
                512,
            ),
        }
        for mode, (factory, model_name, feature_size) in expected.items():
            with self.subTest(mode=mode):
                config = TenserflowML.Config(
                    _settings(ChooseModeMl=mode, ImgDim=32)
                )
                self.assertIs(
                    TenserflowML.model_factory_by_mode(config),
                    factory,
                )
                self.assertEqual(
                    TenserflowML.model_label_by_mode(config),
                    mode,
                )
                model = factory(2, config)
                self.assertEqual(model.name, model_name)
                self.assertEqual(
                    model.get_layer("features").output_shape[-1],
                    feature_size,
                )
                prediction = model(
                    np.zeros((1, 32, 32, 3), dtype=np.float32),
                    training=False,
                ).numpy()
                self.assertEqual(prediction.shape, (1, 2))
                self.assertAlmostEqual(
                    float(np.sum(prediction)),
                    1.0,
                    places=3,
                )
                TenserflowML.release_tensorflow_resources(model)

    def test_every_standard_model_resumes_optimizer_and_weights(self):
        sample_x = np.linspace(
            0.0,
            1.0,
            num=2 * 32 * 32 * 3,
            dtype=np.float32,
        ).reshape((2, 32, 32, 3))
        sample_y = np.asarray(((1.0, 0.0), (0.0, 1.0)), dtype=np.float32)
        for mode in (
            "MobileNetV4",
            "ConvNeXt-Atto",
            "EfficientNet-B0",
            "ResNet18",
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                config = TenserflowML.Config(
                    _settings(
                        ChooseModeMl=mode,
                        ImgDim=32,
                        DropoutRate1=0.0,
                        DropoutRate2=0.0,
                        DropoutRate3=0.0,
                    )
                )
                factory = TenserflowML.model_factory_by_mode(config)
                model = factory(2, config)
                model.train_on_batch(sample_x, sample_y)
                iterations_before_save = int(
                    model.optimizer.iterations.numpy()
                )
                model_path = Path(temporary) / "model.keras"
                model.save(model_path)

                loaded = TenserflowML.keras.models.load_model(
                    model_path,
                    compile=True,
                )
                expected_model = factory(2, config)
                self.assertTrue(
                    TenserflowML._models_are_compatible(
                        loaded,
                        expected_model,
                    )
                )
                self.assertEqual(
                    int(loaded.optimizer.iterations.numpy()),
                    iterations_before_save,
                )
                loaded.train_on_batch(sample_x, sample_y)
                self.assertGreater(
                    int(loaded.optimizer.iterations.numpy()),
                    iterations_before_save,
                )
                TenserflowML.release_tensorflow_resources(
                    model,
                    loaded,
                    expected_model,
                )

    def test_nested_factory_model_compatibility_ignores_generated_names(self):
        config = TenserflowML.Config(
            _settings(ChooseModeMl="EfficientNet-B0", ImgDim=32)
        )
        first = TenserflowML.ModelEfficientNetB0(2, config)
        # Advance Keras' automatic name counters before constructing the same
        # architecture again. Full JSON comparison would reject this model.
        _ = TenserflowML.ModelInst1(2, config)
        second = TenserflowML.ModelEfficientNetB0(2, config)

        self.assertTrue(TenserflowML._models_are_compatible(first, second))

    def test_validation_rejects_unsafe_settings(self):
        with self.assertRaisesRegex(ValueError, "ReduceLRPatience"):
            TenserflowML.Config(_settings(ReduceLRPatience=0))
        with self.assertRaisesRegex(ValueError, "ValidSplit"):
            TenserflowML.Config(_settings(ValidSplit=0.8, TestSplit=0.2))
        with self.assertRaisesRegex(ValueError, "at least 32"):
            TenserflowML.Config(
                _settings(ChooseModeMl="EfficientNet-B0", ImgDim=31)
            )

    def test_active_training_has_no_automatic_early_stopping(self):
        fit_source = inspect.getsource(TenserflowML.Fit)
        self.assertNotIn("EarlyStopping", fit_source)

    def test_manual_stop_finishes_epoch_and_stops_before_next_epoch(self):
        events = []
        callback = ProgressCallback(
            lambda message, value=None, meta=None: events.append(
                (message, value, meta)
            ),
            stop_requested=lambda: True,
        )

        class FakeModel:
            stop_training = False

        callback.set_model(FakeModel())
        callback.set_params({"epochs": 200, "steps": 2})
        callback.on_train_begin()
        callback.on_epoch_begin(0)
        callback.on_epoch_end(
            0,
            {
                "loss": 0.5,
                "accuracy": 0.8,
                "val_loss": 0.6,
                "val_accuracy": 0.75,
            },
        )

        self.assertTrue(callback.stopped)
        self.assertTrue(callback.model.stop_training)
        self.assertTrue(
            any(
                isinstance(meta, dict) and meta.get("phase") == "stopping"
                for _, _, meta in events
            )
        )

    def test_requested_epochs_complete_and_create_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _create_group_dataset(root)
            config = TenserflowML.Config(_settings(Epochs=3))
            history = TenserflowML.Fit(root, config)

            self.assertEqual(len(history.history["loss"]), 3)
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
