from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from QT import backend


class ModelDiscoveryTests(unittest.TestCase):
    def test_discovers_only_model_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            samples_model = root / "Wheat Model"
            trained_model = root / "Barley Model"
            unrelated = root / "Documents"
            (samples_model / "SAMPLES").mkdir(parents=True)
            trained_model.mkdir()
            (trained_model / "model.keras").write_bytes(b"model")
            unrelated.mkdir()
            (root / "readme.txt").write_text("ignore", encoding="utf-8")

            result = backend.discover_model_folders(str(root))

            self.assertTrue(result["ok"])
            self.assertEqual(
                [model["name"] for model in result["models"]],
                ["Barley Model", "Wheat Model"],
            )
            self.assertFalse(result["models"][0]["has_samples"])
            self.assertTrue(result["models"][0]["has_model"])
            self.assertTrue(result["models"][1]["has_samples"])

    def test_missing_models_root_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing"
            result = backend.discover_model_folders(str(missing))

            self.assertFalse(result["ok"])
            self.assertEqual(result["models"], [])


if __name__ == "__main__":
    unittest.main()
