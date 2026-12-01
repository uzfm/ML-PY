from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from report_analyzer import _read_effective_split, analyze_reports


class ReportAnalyzerTests(unittest.TestCase):
    def test_generates_specific_findings_and_actions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            classification = root / "classification_report"
            features = root / "feature_analysis"
            classification.mkdir()
            features.mkdir()
            payload = {
                "count": 110,
                "accuracy": 0.8,
                "balanced_accuracy": 0.65,
                "report": {
                    "Good": {"precision": 0.95, "recall": 0.70, "f1-score": 0.81, "support": 100},
                    "Defect": {"precision": 0.25, "recall": 0.60, "f1-score": 0.35, "support": 10},
                    "accuracy": 0.8,
                    "macro avg": {"precision": 0.60, "recall": 0.65, "f1-score": 0.58, "support": 110},
                    "weighted avg": {"precision": 0.89, "recall": 0.80, "f1-score": 0.84, "support": 110},
                },
                "confusion_matrix": [[70, 30], [4, 6]],
            }
            (classification / "classification_report.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            with (classification / "test_predictions.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["relative_path", "actual", "predicted", "confidence", "correct"])
                writer.writerow(["a.png", "Good", "Defect", 0.92, 0])
                writer.writerow(["b.png", "Good", "Good", 0.95, 1])
            (features / "embedding_metrics.json").write_text(
                json.dumps({"silhouette_true_labels": 0.05}), encoding="utf-8"
            )
            (features / "summary.txt").write_text(
                "Class summary\n"
                "Good: count=100, intra_mean=5.0, intra_std=1.0\n"
                "Defect: count=10, intra_mean=5.0, intra_std=1.0\n\n"
                "Inter-class distances\nGood <-> Defect: 2.0\n",
                encoding="utf-8",
            )
            run = root / "training_runs" / "run_001"
            run.mkdir(parents=True)
            (run / "split_manifest.json").write_text(
                json.dumps(
                    {
                        "split_mode": "stratified_random",
                        "validation_split": 0.2,
                        "test_split": 0.1,
                        "random_seed": 42,
                        "samples": [
                            {"split": "train"},
                            {"split": "validation"},
                            {"split": "test"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (root / "Settings.txt").write_text(
                f"RunDirectory: {run}\nGroupSource: parent_folder\n",
                encoding="utf-8",
            )

            result = analyze_reports(root)

            self.assertTrue(result.output_path.is_file())
            self.assertEqual(len(result.sections), 9)
            self.assertIn("Defect", result.full_html)
            self.assertIn("Interactive Model Graph Analysis", result.full_html)
            self.assertIn("Audit confident errors", result.full_html)
            self.assertIn("Інтерактивний аналіз", result.localized_html["uk"])
            self.assertIn("впевненістю", result.localized_html["uk"])
            self.assertIn("Що таке незалежний test split", result.localized_html["uk"])
            self.assertIn("3000 зображень одного класу проти 30", result.localized_html["uk"])
            self.assertIn("Good = 100", result.localized_html["uk"])
            self.assertIn("Defect = 10", result.localized_html["uk"])
            self.assertIn("SplitMode=stratified_random", result.full_html)
            self.assertIn("Train=70.0%", result.full_html)
            self.assertIn("ValidSplit=20.0%", result.full_html)
            self.assertIn("TestSplit=10.0%", result.full_html)
            self.assertIn("Train, Validation and Test", result.full_html)
            self.assertTrue(result.localized_paths["uk"].is_file())
            structural_tags = ("<div class=", "<table>", "<tr>", "<th>", "<ul>", "<li>", "<ol>")
            self.assertEqual(
                [result.localized_html["en"].count(tag) for tag in structural_tags],
                [result.localized_html["uk"].count(tag) for tag in structural_tags],
            )
            number_pattern = r"(?<![A-Za-z_])\d+(?:\.\d+)?%?|\d+(?:\.\d+)?:1"
            self.assertEqual(
                re.findall(number_pattern, result.localized_html["en"]),
                re.findall(number_pattern, result.localized_html["uk"]),
            )

    def test_missing_classification_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Classification report"):
                analyze_reports(temporary)

    def test_external_split_percentages_come_from_manifest_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "training_runs" / "run_external"
            run.mkdir(parents=True)
            rows = (
                [{"split": "train"}] * 20
                + [{"split": "validation"}] * 5
                + [{"split": "test"}] * 15
            )
            (run / "split_manifest.json").write_text(
                json.dumps({
                    "split_mode": "external_paths",
                    "validation_split": 0.1,
                    "test_split": 0.1,
                    "samples": rows,
                }),
                encoding="utf-8",
            )
            (root / "Settings.txt").write_text(
                f"RunDirectory: {run}\n", encoding="utf-8"
            )
            info = _read_effective_split(root, "")

            self.assertEqual(info["mode"], "external_paths")
            self.assertEqual(info["train"], 0.5)
            self.assertEqual(info["validation"], 0.125)
            self.assertEqual(info["test"], 0.375)


if __name__ == "__main__":
    unittest.main()
