from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtWidgets import QApplication

from QT import main as main_module


backend = main_module.backend
TrainerWindow = main_module.TrainerWindow


class SplitControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_external_controls_and_automatic_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            (model / "SAMPLES" / "Good").mkdir(parents=True)
            (model / "SAMPLES" / "Bad").mkdir(parents=True)
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps({
                    "models_root": str(root),
                    "dataset_path": str(model),
                    "settings": {
                        "SplitMode": "stratified_random",
                        "ValidSplit": "0.1",
                        "TestSplit": "0.3",
                    },
                }),
                encoding="utf-8",
            )
            with (
                patch.object(backend, "SETTINGS_PATH", settings_path),
                patch.object(backend, "LOG_PATH", root / "app.log"),
            ):
                window = TrainerWindow()
                try:
                    self.assertTrue(window.fields["TestSplit"].isReadOnly())
                    self.assertEqual(window.fields["TestSplit"].text(), "0.1")
                    self.assertFalse(window.use_validation_path.isEnabled())
                    self.assertFalse(window.validation_path_edit.isEnabled())

                    window.set_widget_value("SplitMode", "external_paths")
                    window.update_external_split_controls()
                    self.assertTrue(window.use_validation_path.isEnabled())
                    self.assertFalse(window.validation_path_edit.isEnabled())

                    window.use_validation_path.setChecked(True)
                    self.assertTrue(window.validation_path_edit.isEnabled())
                    self.assertFalse(window.test_path_edit.isEnabled())

                    window.validation_path_edit.setText(str(root / "control"))
                    window.use_shared_validation_test_path.setChecked(True)
                    self.assertTrue(window.use_validation_path.isChecked())
                    self.assertTrue(window.use_test_path.isChecked())
                    self.assertFalse(window.test_path_edit.isEnabled())
                    self.assertEqual(
                        window.test_path_edit.text(),
                        window.validation_path_edit.text(),
                    )

                    window.fields["ValidSplit"].setText("0.2")
                    settings = window.collect_settings()
                    self.assertEqual(settings["TestSplit"], "0.2")
                    self.assertTrue(settings["UseSharedValidationTestPath"])
                finally:
                    window.timer.stop()
                    window.close()


if __name__ == "__main__":
    unittest.main()
