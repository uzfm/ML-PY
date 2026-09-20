import tempfile
import unittest
import json
from pathlib import Path
from unittest import mock

import TenserflowML


def settings(**overrides):
    values = {
        "Epochs": 1,
        "BatchSize": 8,
        "ImgDim": 32,
        "ValidSplit": 0.1,
        "TestSplit": 0.1,
        "Colour": "RGB",
        "ChooseModeMl": "EfficientNet-B0",
        "Initialization": "From Scratch",
    }
    values.update(overrides)
    return values


class NamedModelArtifactTests(unittest.TestCase):
    def test_initialization_does_not_change_architecture_filename(self):
        scratch = TenserflowML.Config(settings())
        pretrained = TenserflowML.Config(
            settings(Initialization="Pretrained + Fine-tuning")
        )

        self.assertEqual(
            TenserflowML.model_artifact_stem(scratch),
            "EfficientNet-B0",
        )
        self.assertEqual(
            TenserflowML.model_artifact_stem(pretrained),
            "EfficientNet-B0",
        )

    def test_existing_legacy_model_is_found_regardless_of_initialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "keras_models"
            model_dir.mkdir()
            trained = model_dir / "EfficientNet-B0__from-scratch.keras"
            trained.write_bytes(b"trained")
            config = TenserflowML.Config(
                settings(Initialization="Pretrained + Fine-tuning")
            )

            self.assertEqual(
                TenserflowML.find_saved_model_artifact(root, config),
                trained,
            )

    def test_pretrained_rejects_architecture_without_real_weights(self):
        with self.assertRaisesRegex(
            ValueError, "available only for EfficientNet-B0"
        ):
            TenserflowML.Config(
                settings(
                    ChooseModeMl="ResNet18",
                    Initialization="Pretrained + Fine-tuning",
                )
            )

    def test_export_replaces_single_root_onnx(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = TenserflowML.Config(settings())
            paths = TenserflowML.model_artifact_paths(root, config)
            paths["directory"].mkdir(parents=True)
            paths["keras"].write_bytes(b"keras")
            (root / "model.onnx").write_bytes(b"old")

            def fake_convert(model_path, device):
                Path(model_path).with_name("model.onnx").write_bytes(b"new")

            with mock.patch.object(
                TenserflowML, "_convert_to_onnx", side_effect=fake_convert
            ):
                output = TenserflowML.export_selected_model_to_onnx(
                    root, config
                )

            self.assertEqual(Path(output), root / "model.onnx")
            self.assertEqual((root / "model.onnx").read_bytes(), b"new")
            self.assertFalse((paths["directory"] / "model.onnx").exists())

    def test_tensor_rescaling_config_is_made_json_serializable(self):
        config = TenserflowML.Config(
            settings(Initialization="Pretrained + Fine-tuning")
        )
        with mock.patch.object(
            TenserflowML.keras.applications,
            "EfficientNetB0",
        ) as factory:
            inputs = TenserflowML.keras.Input((32, 32, 3))
            rescaling = TenserflowML.layers.Rescaling(
                TenserflowML.tf.constant([1.0, 2.0, 3.0]),
                name="tensor_rescaling",
            )
            outputs = TenserflowML.layers.GlobalAveragePooling2D()(
                rescaling(inputs)
            )
            factory.return_value = TenserflowML.keras.Model(inputs, outputs)
            model = TenserflowML.ModelEfficientNetB0(2, config)

        backbone = model.get_layer("efficientnet_b0_backbone")
        serialized_layer = backbone.get_layer("tensor_rescaling")
        json.dumps(serialized_layer.get_config())


if __name__ == "__main__":
    unittest.main()
