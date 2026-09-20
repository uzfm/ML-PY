from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from QT import backend


class AnalysisMoveTests(unittest.TestCase):
    def setUp(self) -> None:
        with backend.STATE_LOCK:
            self.previous_dataset_path = backend.STATE.dataset_path
            self.previous_analysis = backend.STATE.analysis
            self.previous_status = backend.STATE.status
            self.previous_progress = backend.STATE.progress

    def tearDown(self) -> None:
        with backend.STATE_LOCK:
            backend.STATE.dataset_path = self.previous_dataset_path
            backend.STATE.analysis = self.previous_analysis
            backend.STATE.status = self.previous_status
            backend.STATE.progress = self.previous_progress

    def test_batch_move_preserves_groups_and_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            source_class = samples / "Class A"
            target_class = samples / "Class B"
            (source_class / "batch_01").mkdir(parents=True)
            (target_class / "batch_01").mkdir(parents=True)

            unique_source = source_class / "unique.bmp"
            conflict_source = source_class / "batch_01" / "same.bmp"
            existing_target = target_class / "batch_01" / "same.bmp"
            unique_source.write_bytes(b"unique")
            conflict_source.write_bytes(b"source")
            existing_target.write_bytes(b"existing")

            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)
                backend.STATE.analysis = {
                    "predictions": {
                        "Class A": [
                            {"path": "Class A/unique.bmp"},
                            {"path": "Class A/batch_01/same.bmp"},
                            {"path": "Class A/keep.bmp"},
                        ]
                    }
                }
            with patch.object(backend, "LOG_PATH", dataset / "app.log"):
                result = backend.move_images_to_class(
                    [
                        "Class A/unique.bmp",
                        "Class A/batch_01/same.bmp",
                        "Class B/batch_01/same.bmp",
                    ],
                    "Class B",
                )

            self.assertTrue(result["ok"])
            self.assertEqual(result["moved"], 2)
            self.assertEqual(result["renamed"], 1)
            self.assertEqual(
                set(result["source_paths"]),
                {
                    "Class A/unique.bmp",
                    "Class A/batch_01/same.bmp",
                },
            )
            self.assertFalse(unique_source.exists())
            self.assertFalse(conflict_source.exists())
            self.assertEqual((target_class / "unique.bmp").read_bytes(), b"unique")
            self.assertEqual(existing_target.read_bytes(), b"existing")
            renamed = target_class / "batch_01" / "Class A__same.bmp"
            self.assertEqual(renamed.read_bytes(), b"source")
            with backend.STATE_LOCK:
                remaining = backend.STATE.analysis["predictions"]["Class A"]
                self.assertEqual(
                    remaining,
                    [{"path": "Class A/keep.bmp"}],
                )

    def test_move_rejects_paths_outside_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            (samples / "Class A").mkdir(parents=True)
            (samples / "Class B").mkdir(parents=True)
            outside = dataset / "outside.bmp"
            outside.write_bytes(b"outside")
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)

            result = backend.move_images_to_class(
                ["../outside.bmp"],
                "Class B",
            )

            self.assertFalse(result["ok"])
            self.assertTrue(outside.exists())

    def test_apply_analysis_predictions_moves_each_image_to_predicted_class(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            class_a = samples / "Class A"
            class_b = samples / "Class B"
            class_a.mkdir(parents=True)
            class_b.mkdir(parents=True)
            wrong = class_a / "wrong.bmp"
            correct = class_b / "correct.bmp"
            collision = class_b / "wrong.bmp"
            wrong.write_bytes(b"wrong")
            correct.write_bytes(b"correct")
            collision.write_bytes(b"existing")
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)
                backend.STATE.busy = False
                backend.STATE.analysis = {
                    "predictions": {
                        "Class B": [
                            {"path": "Class A/wrong.bmp", "score": 0.96},
                            {"path": "Class B/correct.bmp", "score": 0.99},
                        ]
                    }
                }
            with patch.object(backend, "LOG_PATH", dataset / "app.log"):
                result = backend.apply_analysis_predictions()

            self.assertTrue(result["ok"])
            self.assertEqual(result["moved"], 1)
            self.assertEqual(result["unchanged"], 1)
            self.assertEqual(result["renamed"], 1)
            self.assertFalse(wrong.exists())
            self.assertEqual(collision.read_bytes(), b"existing")
            self.assertEqual((class_b / "Class A__wrong.bmp").read_bytes(), b"wrong")
            with backend.STATE_LOCK:
                self.assertIsNone(backend.STATE.analysis)

    def test_apply_analysis_predictions_leaves_low_confidence_image_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            class_a = samples / "Class A"
            class_b = samples / "Class B"
            class_a.mkdir(parents=True)
            class_b.mkdir(parents=True)
            uncertain = class_a / "uncertain.bmp"
            uncertain.write_bytes(b"uncertain")
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)
                backend.STATE.busy = False
                backend.STATE.analysis = {
                    "predictions": {
                        "Class B": [
                            {"path": "Class A/uncertain.bmp", "score": 0.79}
                        ]
                    }
                }
            with patch.object(backend, "LOG_PATH", dataset / "app.log"):
                result = backend.apply_analysis_predictions(0.80)

            self.assertTrue(result["ok"])
            self.assertEqual(result["moved"], 0)
            self.assertEqual(result["below_threshold"], 1)
            self.assertTrue(uncertain.exists())
            self.assertFalse((class_b / "uncertain.bmp").exists())
            self.assertEqual(result["category_stats"][0]["decision"], "Below threshold")
            self.assertEqual(result["category_stats"][0]["source_class"], "Class A")
            self.assertEqual(result["category_stats"][0]["predicted_class"], "Class B")
            self.assertEqual(result["category_stats"][0]["count"], 1)
            with backend.STATE_LOCK:
                self.assertEqual(
                    backend.STATE.analysis["predictions"]["Class B"][0]["path"],
                    "Class A/uncertain.bmp",
                )

    def test_preview_analysis_predictions_does_not_move_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            class_a = samples / "Class A"
            class_b = samples / "Class B"
            class_a.mkdir(parents=True)
            class_b.mkdir(parents=True)
            source = class_a / "preview.bmp"
            source.write_bytes(b"preview")
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)
                backend.STATE.busy = False
                backend.STATE.analysis = {
                    "predictions": {
                        "Class B": [
                            {"path": "Class A/preview.bmp", "score": 0.95}
                        ]
                    }
                }

            preview = backend.preview_analysis_predictions(0.90)

            self.assertTrue(preview["ok"])
            self.assertEqual(preview["will_move"], 1)
            self.assertEqual(preview["category_stats"][0]["moved"], 1)
            self.assertTrue(source.exists())
            self.assertFalse((class_b / "preview.bmp").exists())

    def test_start_apply_analysis_predictions_reports_background_completion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            class_a = samples / "Class A"
            class_b = samples / "Class B"
            class_a.mkdir(parents=True)
            class_b.mkdir(parents=True)
            source = class_a / "move.bmp"
            source.write_bytes(b"move")
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)
                backend.STATE.busy = False
                backend.STATE.analysis_apply_result = None
                backend.STATE.analysis = {
                    "predictions": {
                        "Class B": [
                            {"path": "Class A/move.bmp", "score": 0.95}
                        ]
                    }
                }
            with patch.object(backend, "LOG_PATH", dataset / "app.log"):
                started = backend.start_apply_analysis_predictions(0.90)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    state = backend.state_dict()
                    if not state["busy"]:
                        break
                    time.sleep(0.01)

            state = backend.state_dict()
            self.assertTrue(started["ok"])
            self.assertFalse(state["busy"])
            self.assertEqual(state["analysis_apply_result"]["status"], "completed")
            self.assertEqual(state["analysis_apply_result"]["moved"], 1)
            self.assertEqual(state["progress_value"], 100)
            self.assertEqual(state["eta"], "Done")
            self.assertTrue((class_b / "move.bmp").exists())

    def test_start_analysis_all_classes_combines_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            samples = dataset / "SAMPLES"
            (samples / "Class A").mkdir(parents=True)
            (samples / "Class B").mkdir(parents=True)
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)
                backend.STATE.busy = False
                backend.STATE.analysis = None

            def fake_analysis(folder, config):
                return {
                    "ok": True,
                    "predictions": {
                        folder: [
                            {
                                "path": f"{folder}/sample.bmp",
                                "score": 0.95,
                                "predicted": folder,
                            }
                        ]
                    },
                }

            with (
                patch.object(backend, "analyze_folder", side_effect=fake_analysis),
                patch.object(backend, "LOG_PATH", dataset / "app.log"),
            ):
                started = backend.start_analysis_all_classes({})
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    state = backend.state_dict()
                    if not state["busy"]:
                        break
                    time.sleep(0.01)

            state = backend.state_dict()
            self.assertTrue(started["ok"])
            self.assertFalse(state["busy"])
            self.assertEqual(state["status"], "All-class analysis completed")
            self.assertTrue(state["analysis"]["all_classes"])
            self.assertEqual(state["analysis"]["total"], 2)
            self.assertEqual(set(state["analysis"]["predictions"]), {"Class A", "Class B"})

    def test_open_folder_uses_selected_samples_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            selected = dataset / "SAMPLES" / "Class A"
            selected.mkdir(parents=True)
            with backend.STATE_LOCK:
                backend.STATE.dataset_path = str(dataset)

            with (
                patch.object(backend.os, "startfile") as startfile,
                patch.object(backend, "LOG_PATH", dataset / "app.log"),
            ):
                result = backend.open_samples_folder("Class A")

            self.assertTrue(result["ok"])
            startfile.assert_called_once_with(str(selected.resolve()))


if __name__ == "__main__":
    unittest.main()
