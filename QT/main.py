from __future__ import annotations

import argparse
import ctypes
import hashlib
import html
import json
import os
import re
import sys
from pathlib import Path


FROZEN = bool(getattr(sys, "frozen", False))
QT_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
ROOT = QT_DIR if FROZEN else QT_DIR.parent
for path in (QT_DIR, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.__stdout__ = sys.stdout
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
    sys.__stderr__ = sys.stderr

# Load Qt before TensorFlow. TensorFlow 2.10 and PyQt6 ship native DLLs
# with overlapping dependencies; importing backend first can make QtCore.dll
# fail with "The specified procedure could not be found" on Windows.
from PyQt6.QtCore import QUrl, Qt, QTimer

import backend

# Keep user-changing settings and logs beside the Qt executable, where they
# remain writable and survive application upgrades.
if FROZEN:
    backend.BASE_DIR = QT_DIR
    backend.PARENT_DIR = QT_DIR
    backend.APP_ROOT = ROOT
    backend.SETTINGS_PATH = QT_DIR / "settings.json"
    backend.LOG_PATH = QT_DIR / "app.log"
import qdarktheme
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QDoubleValidator,
    QIcon,
    QIntValidator,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

APP_STYLE = """
QMainWindow { background: #0b0f14; }
QFrame#card, QGroupBox {
    background: #161b22;
    border: 1px solid rgba(255, 255, 255, 24);
    border-radius: 14px;
}
QGroupBox {
    margin-top: 12px;
    padding: 14px 10px 10px;
    font-weight: 700;
    color: #ffffff;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
QLineEdit, QComboBox, QTextEdit, QTreeWidget, QListWidget {
    background: #070a0e;
    border: 1px solid rgba(255, 255, 255, 28);
    border-radius: 9px;
    padding: 7px;
}
QPushButton {
    border-radius: 9px;
    padding: 9px 13px;
    font-weight: 650;
}
QPushButton#primary {
    color: #07111b;
    border: 0;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #4cc9f0,stop:1 #7c3aed);
}
QPushButton#primary:hover { background: #63d5f5; }
QPushButton:disabled {
    color: #68707a;
    background: #242a31;
    border: 1px solid #343b44;
}
QPushButton#primary:disabled {
    color: #727a84;
    background: #292f36;
    border: 1px solid #3a424c;
}
QToolTip {
    color: #ffffff;
    background-color: #101820;
    border: 2px solid #4cc9f0;
    border-radius: 8px;
    padding: 14px;
    font-size: 17px;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid rgba(255, 255, 255, 24);
    border-radius: 0 0 12px 12px;
    background: #161b22;
}
QTabBar::tab {
    min-width: 120px;
    padding: 12px 16px;
    margin-right: 4px;
    border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 10px 10px 0 0;
    background: #0f141b;
    color: #8b949e;
    font-weight: 700;
}
QTabBar::tab:selected { color: #ffffff; background: #20283a; border-color: #4cc9f0; }
QProgressBar { border-radius: 7px; background: #0f141b; text-align: center; min-height: 14px; }
QProgressBar::chunk { border-radius: 7px; background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #4cc9f0,stop:1 #7c3aed); }
QLabel#muted { color: #8b949e; }
QLabel#metric {
    background: #070a0e;
    border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 9px;
    padding: 9px;
    font-size: 15px;
    font-weight: 700;
}
"""


BATCH_SIZE_OPTIONS = [
    str(value)
    for value in range(250, 4001, 250)
]

IMAGE_DIMENSION_OPTIONS = [
    str(value)
    for value in (32, 64, 100, 160, 200, 256)
]


FIELD_SPECS = [
    ("TrainingMode", "Training Mode", "combo", ["quick", "normal", "accurate"]),
    (
        "Initialization",
        "New Model Initialization",
        "combo",
        ["From Scratch", "Pretrained + Fine-tuning"],
    ),
    ("Epochs", "Epochs", "text", None),
    ("BatchSize", "BatchSize", "combo", BATCH_SIZE_OPTIONS),
    ("ImgDim", "ImgDim", "combo", IMAGE_DIMENSION_OPTIONS),
    (
        "SplitMode",
        "Split Mode",
        "combo",
        ["stratified_random", "external_paths"],
    ),
    ("ValidSplit", "Validation/Test split", "text", None),
    ("TestSplit", "TestSplit (automatic)", "text", None),
    ("Colour", "Colour", "combo", ["RGB", "GRAY"]),
    (
        "ChooseModeMl",
        "ChooseModeMl",
        "combo",
        [
            "FastCNN",
            "BalancedCNN",
            "ComplexCNN",
            "MobileNetV4",
            "ConvNeXt-Atto",
            "EfficientNet-B0",
            "ResNet18",
            "ModelBEANS",
        ],
    ),
    ("WeightSource", "ModelBEANS weights file", "text", None),
]

INTEGER_FIELDS = {
    "Epochs", "BatchSize", "ImgDim",
}
FLOAT_FIELD_RANGES = {
    "ValidSplit": (0.000001, 0.499999),
    "TestSplit": (0.000001, 0.499999),
}
ROLE_PATH = int(Qt.ItemDataRole.UserRole)
ROLE_KIND = ROLE_PATH + 1
MASTER_TRAINING_PASSWORD = "1304"
TRAINING_PASSWORD_HASH_KEY = "_TrainingAccessPasswordHash"

PRESETS = {}

def button(text: str, slot, primary: bool = False) -> QPushButton:
    control = QPushButton(text)
    if primary:
        control.setObjectName("primary")
    control.clicked.connect(slot)
    return control


def scroll_page(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    return area


class TrainerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ML MicrOptik")
        self.setWindowIcon(QIcon(str(ROOT / "AI.ico")))
        self.resize(1540, 920)
        self.setMinimumSize(1120, 700)
        self.fields: dict[str, QLineEdit | QComboBox] = {}
        self.metric_labels: dict[str, QLabel] = {}
        self.selected_image = ""
        self.analysis_result_signature = None
        self.last_analyzed_class_name = ""
        self.last_log = ""
        self.sort_result_signature = None
        self.analysis_apply_result_signature = None
        self.analysis_preview_ready = False
        self.analysis_preview_threshold = None
        self.all_class_preview_signature = None
        self.scenario_active = False
        self.scenario_stage = "idle"
        self.scenario_cycle = 0
        self.scenario_best_val = 0.0
        self.scenario_stagnant_cycles = 0
        self.scenario_last_moved = 0
        self.training_password_hash = ""
        self.training_unlocked = False
        self._build()
        backend.reset_log_file()
        backend.load_settings()
        self.load_settings()
        self.refresh_analysis_tree()
        self.refresh_state()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_state)
        self.timer.start(1000)

    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 14)
        header = QHBoxLayout()
        title = QLabel("ML MicrOptik")
        title.setStyleSheet("font-size: 25px; font-weight: 800; color: #ffffff;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(button("Help", self.show_help))
        root.addLayout(header)
        body = QSplitter(Qt.Orientation.Horizontal)
        body.addWidget(self._settings_card())
        body.addWidget(self._tabs())
        body.setSizes([340, 1160])
        body.setStretchFactor(1, 1)
        root.addWidget(body, 1)
        self.setCentralWidget(central)

    def _settings_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("card")
        card.setMinimumWidth(320)
        layout = QVBoxLayout(card)
        heading = QLabel("Settings")
        heading.setStyleSheet("font-size: 20px; font-weight: 750;")
        layout.addWidget(heading)
        layout.addWidget(QLabel("Models Path"))
        models_path_row = QHBoxLayout()
        self.models_root = QLineEdit()
        self.models_root.setReadOnly(True)
        self.models_root.setPlaceholderText(r"Example: D:\Models")
        models_path_row.addWidget(self.models_root, 1)
        self.select_models_button = button(
            "Select Models Path", self.browse_dataset
        )
        models_path_row.addWidget(self.select_models_button)
        layout.addLayout(models_path_row)
        layout.addWidget(QLabel("Available Models"))
        self.model_selector = QComboBox()
        self.model_selector.setEditable(False)
        self.model_selector.setPlaceholderText("Select a model")
        self.model_selector.currentIndexChanged.connect(
            self.active_model_changed
        )
        layout.addWidget(self.model_selector)
        self.dataset = QLineEdit()
        self.save_settings_button = button(
            "Save", self.save_settings, True
        )
        layout.addWidget(self.save_settings_button)
        self.status_pill = QLabel("Ready")
        self.status_pill.setStyleSheet("color:#4cc9f0; font-weight:700; padding:5px;")
        layout.addWidget(self.status_pill)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        start_row = QHBoxLayout()
        self.start_training_button = button("Start Trainer", self.start_training, True)
        start_row.addWidget(self.start_training_button)
        self.stop_training_button = button("Stop Training", self.stop_training)
        self.stop_training_button.setEnabled(False)
        start_row.addWidget(self.stop_training_button)
        start_row.addStretch(1)
        layout.addLayout(start_row)
        self.status = QTextEdit()
        self.status.setReadOnly(True)
        self.status.setMaximumHeight(90)
        layout.addWidget(self.status)
        metrics = QGridLayout()
        for index, (key, caption) in enumerate([
            ("eta", "ETA"), ("epoch", "Epoch"), ("percent", "Progress %"),
            ("accuracy", "Train Accuracy"),
            ("val_accuracy", "Validation Accuracy"),
            ("test_accuracy", "Test Accuracy"),
            ("model_quality", "Model Quality"),
        ]):
            box = QLabel(f"{caption}\n—")
            box.setObjectName("metric")
            metrics.addWidget(box, index // 2, index % 2)
            self.metric_labels[key] = box
        layout.addLayout(metrics)
        layout.addStretch(1)
        return card

    def _tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.addTab(self._analysis_tab(), "Analysis")
        tabs.addTab(self._sort_tab(), "Sort by type")
        tabs.addTab(self._auto_training_tab(), "Auto Training")
        tabs.addTab(self._charts_tab(), "Charts")
        tabs.addTab(self._reports_tab(), "Analysis Reports")
        tabs.addTab(self._console_tab(), "Console")
        tabs.addTab(self._training_tab(), "Training")
        tabs.currentChanged.connect(self.on_tab_changed)
        self.tabs = tabs
        return tabs

    def _auto_training_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        settings = QGroupBox("Automatic self-training scenario")
        form = QGridLayout(settings)
        specs = [
            ("Confidence threshold", "scenario_threshold", 50, 100, 95, "%"),
            ("Epochs per cycle", "scenario_epochs", 1, 1000, 5, ""),
            ("Maximum cycles", "scenario_max_cycles", 1, 100, 5, ""),
            ("Target validation accuracy", "scenario_target_val", 1, 100, 95, "%"),
            ("Minimum moved images", "scenario_min_moved", 0, 1000000, 1, ""),
            ("Stop after stagnant cycles", "scenario_patience", 1, 20, 2, ""),
        ]
        for index, (label, name, minimum, maximum, value, suffix) in enumerate(specs):
            field = QSpinBox()
            field.setRange(minimum, maximum)
            field.setValue(value)
            field.setSuffix(f" {suffix}" if suffix else "")
            setattr(self, name, field)
            form.addWidget(QLabel(label), index // 2, (index % 2) * 2)
            form.addWidget(field, index // 2, (index % 2) * 2 + 1)
        controls = QHBoxLayout()
        self.scenario_start_button = button("Start Scenario", self.start_auto_training_scenario, True)
        self.scenario_start_button.setToolTip(
            "Runs: analyze all classes, apply high-confidence moves, train for the "
            "configured epochs, then repeat until a stop condition is met."
        )
        self.scenario_stop_button = button("Stop Scenario", self.stop_auto_training_scenario)
        self.scenario_stop_button.setEnabled(False)
        controls.addWidget(self.scenario_start_button)
        controls.addWidget(self.scenario_stop_button)
        self.scenario_status = QLabel("Scenario is not running.")
        self.scenario_status.setStyleSheet(
            "color: #c99a00; font-size: 18px; font-weight: 800;"
        )
        self.scenario_status.setWordWrap(True)
        controls.addWidget(self.scenario_status, 1)
        form.addLayout(controls, 3, 0, 1, 4)
        layout.addWidget(settings)
        self.scenario_results = QTreeWidget()
        self.scenario_results.setHeaderLabels([
            "Cycle", "Stage", "Threshold", "Moved", "Already correct", "Below threshold",
            "Epochs", "Validation accuracy", "Status",
        ])
        for column in range(9):
            self.scenario_results.header().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        layout.addWidget(self.scenario_results, 1)
        warning = QLabel(
            "Validation accuracy controls stopping. The independent test split is never "
            "used to tune or stop the scenario. High-confidence relabeling can reinforce "
            "model errors, so review the scenario log and keep dataset backups."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet("color:#ff8b8b; font-weight:700;")
        layout.addWidget(warning)
        return page

    def _sort_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        folder_group = QGroupBox("Sort an external folder by model prediction")
        folder_layout = QVBoxLayout(folder_group)
        folder_layout.addWidget(QLabel(
            "Select a source folder with images. Files directly in that folder "
            "will be moved into folders predicted by the selected model."
        ))
        source_row = QHBoxLayout()
        self.sort_source = QLineEdit()
        self.sort_source.setReadOnly(True)
        self.sort_source.setPlaceholderText("Source folder")
        source_row.addWidget(self.sort_source, 1)
        source_row.addWidget(button("Select Source Folder", self.select_sort_source))
        folder_layout.addLayout(source_row)
        output_row = QHBoxLayout()
        self.sort_output = QLineEdit()
        self.sort_output.setReadOnly(True)
        self.sort_output.setPlaceholderText("Output folder")
        output_row.addWidget(self.sort_output, 1)
        output_row.addWidget(button("Select Output Folder", self.select_sort_output))
        output_row.addWidget(button("Open Output Folder", self.open_sort_output))
        folder_layout.addLayout(output_row)
        controls = QHBoxLayout()
        self.sort_button = button("Sort", self.start_sorting, True)
        controls.addWidget(self.sort_button)
        controls.addWidget(button("Refresh", self.refresh_sort_results))
        self.sort_summary = QLabel("No sorting run yet.")
        self.sort_summary.setObjectName("muted")
        controls.addWidget(self.sort_summary, 1)
        folder_layout.addLayout(controls)
        self.sort_results = QTreeWidget()
        self.sort_results.setHeaderLabels(["Type", "Images", "Preview"])
        self.sort_results.setIconSize(QPixmap(80, 60).size())
        sort_header = self.sort_results.header()
        sort_header.setStretchLastSection(False)
        for column in range(3):
            sort_header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.sort_results.setMaximumHeight(250)
        folder_layout.addWidget(self.sort_results)
        layout.addWidget(folder_group)

        prediction_group = QGroupBox("Apply completed Analysis predictions to dataset classes")
        prediction_layout = QVBoxLayout(prediction_group)
        prediction_layout.addWidget(QLabel(
            "Uses confidence values from the latest completed Run Model Analysis. "
            "Only predictions at or above the threshold are applied; lower-confidence "
            "images stay in their current folders."
        ))
        prediction_controls = QHBoxLayout()
        prediction_controls.addWidget(QLabel("Minimum confidence"))
        self.analysis_move_threshold = QSpinBox()
        self.analysis_move_threshold.setRange(1, 100)
        self.analysis_move_threshold.setValue(90)
        self.analysis_move_threshold.setSuffix(" %")
        self.analysis_move_threshold.setToolTip(
            "An image is moved only when model confidence is at least this percentage."
        )
        prediction_controls.addWidget(self.analysis_move_threshold)
        self.auto_sort_predictions_button = button(
            "Review Predictions",
            self.apply_model_predictions_to_classes,
            True,
        )
        prediction_controls.addWidget(self.auto_sort_predictions_button)
        self.analyze_all_classes_button = button(
            "Analyze All Classes",
            self.analyze_all_classes,
            True,
        )
        prediction_controls.addWidget(self.analyze_all_classes_button)
        self.move_approved_predictions_button = button(
            "Move Approved Images",
            self.move_approved_predictions,
            True,
        )
        self.move_approved_predictions_button.setEnabled(False)
        prediction_controls.addWidget(self.move_approved_predictions_button)
        self.analysis_move_summary = QLabel("Run Model Analysis first.")
        self.analysis_move_summary.setObjectName("muted")
        prediction_controls.addWidget(self.analysis_move_summary, 1)
        prediction_layout.addLayout(prediction_controls)
        self.analysis_move_results = QTreeWidget()
        self.analysis_move_results.setHeaderLabels(
            [
                "Decision",
                "From class",
                "Predicted class",
                "Images",
                "Moved",
                "Already correct",
                "Confidence",
            ]
        )
        move_header = self.analysis_move_results.header()
        move_header.setStretchLastSection(False)
        for column in range(7):
            move_header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        prediction_layout.addWidget(self.analysis_move_results, 1)
        layout.addWidget(prediction_group, 1)
        return page

    def select_sort_source(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select source folder", str(ROOT))
        if selected:
            self.sort_source.setText(selected)

    def select_sort_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select output folder", str(ROOT))
        if selected:
            self.sort_output.setText(selected)

    def start_sorting(self) -> None:
        result = backend.start_sorting(
            self.sort_source.text().strip(),
            self.sort_output.text().strip(),
            self.collect_settings(),
        )
        self.status.setPlainText(result.get("message", "Sorting requested"))
        if not result.get("ok"):
            QMessageBox.warning(self, "Sort by type", result.get("message", "Sorting failed."))

    def open_sort_output(self) -> None:
        result = backend.open_sort_output(self.sort_output.text().strip())
        if not result.get("ok"):
            QMessageBox.warning(self, "Sort by type", result.get("message", "Cannot open folder."))

    def refresh_sort_results(self) -> None:
        state = backend.state_dict()
        result = state.get("sort_result") or {}
        signature = (
            result.get("processed", 0), result.get("moved", 0),
            result.get("errors", 0), tuple(sorted((result.get("classes") or {}).items())),
        )
        if signature == self.sort_result_signature:
            return
        self.sort_result_signature = signature
        self.sort_results.clear()
        classes = result.get("classes") or {}
        previews = result.get("previews") or {}
        for label in sorted(classes, key=str.lower):
            item = QTreeWidgetItem([label, str(classes[label]), ""])
            preview = previews.get(label)
            if preview and Path(preview).is_file():
                item.setIcon(2, QIcon(preview))
            self.sort_results.addTopLevelItem(item)
        self.sort_results.resizeColumnToContents(0)
        self.sort_results.resizeColumnToContents(1)
        self.sort_results.resizeColumnToContents(2)
        if result:
            self.sort_summary.setText(
                f"Processed: {result.get('processed', 0)}/{result.get('total', 0)} | "
                f"Moved: {result.get('moved', 0)} | Errors: {result.get('errors', 0)}"
            )
        else:
            self.sort_summary.setText("No sorting run yet.")

    def _training_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)

        access = QGroupBox("Training Access")
        access_layout = QGridLayout(access)
        access_layout.addWidget(QLabel("Password"), 0, 0)
        self.training_password = QLineEdit()
        self.training_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.training_password.setPlaceholderText("Enter password")
        self.training_password.returnPressed.connect(self.unlock_training)
        access_layout.addWidget(self.training_password, 0, 1)
        access_layout.addWidget(button("Unlock", self.unlock_training), 0, 2)
        self.lock_training_button = button("Lock", self.lock_training)
        access_layout.addWidget(self.lock_training_button, 0, 3)
        self.change_training_password_button = button(
            "Change Password", self.change_training_password
        )
        access_layout.addWidget(self.change_training_password_button, 0, 4)
        self.training_access_status = QLabel(
            "Locked. Epochs and Data Split can be changed."
        )
        self.training_access_status.setObjectName("muted")
        access_layout.addWidget(self.training_access_status, 1, 0, 1, 5)
        outer.addWidget(access)

        top = QHBoxLayout()
        self.release_model_button = button("Release Model", self.release_model)
        top.addWidget(self.release_model_button)
        self.export_onnx_button = button(
            "Export Selected to ONNX", self.export_selected_to_onnx
        )
        top.addWidget(self.export_onnx_button)
        top.addStretch(1)
        outer.addLayout(top)
        grid = QGridLayout()
        groups = [
            ("Training Mode", ["TrainingMode", "Initialization"]),
            (
                "Model and Images",
                ["Epochs", "BatchSize", "ImgDim", "Colour", "ChooseModeMl", "WeightSource"],
            ),
            (
                "Data Split",
                ["SplitMode", "ValidSplit", "TestSplit"],
            ),
        ]
        spec_map = {item[0]: item for item in FIELD_SPECS}
        for index, (title, keys) in enumerate(groups):
            group = QGroupBox(title)
            form = QFormLayout(group)
            for key in keys:
                _, label, kind, options = spec_map[key]
                if kind == "combo":
                    field = QComboBox()
                    field.setEditable(False)
                    field.addItems(options or [])
                else:
                    field = QLineEdit()
                    if key in INTEGER_FIELDS:
                        minimum = 0 if key == "RandomSeed" else 1
                        field.setValidator(QIntValidator(minimum, 1_000_000, field))
                    elif key in FLOAT_FIELD_RANGES:
                        minimum, maximum = FLOAT_FIELD_RANGES[key]
                        validator = QDoubleValidator(
                            minimum, maximum, 9, field
                        )
                        validator.setNotation(
                            QDoubleValidator.Notation.StandardNotation
                        )
                        field.setValidator(validator)
                self.fields[key] = field
                if key == "WeightSource":
                    row = QHBoxLayout()
                    row.addWidget(field, 1)
                    row.addWidget(button("Browse H5", self.browse_weight_source))
                    form.addRow(label, row)
                else:
                    form.addRow(label, field)
            if title == "Data Split":
                self.use_validation_path = QCheckBox(
                    "Use external validation dataset"
                )
                self.validation_path_edit = QLineEdit()
                self.validation_path_edit.setPlaceholderText(
                    "Validation folder or folder containing SAMPLES"
                )
                self.validation_path_button = button(
                    "Browse", self.browse_validation_path
                )
                validation_row = QHBoxLayout()
                validation_row.addWidget(self.validation_path_edit, 1)
                validation_row.addWidget(self.validation_path_button)
                form.addRow(self.use_validation_path, validation_row)

                self.use_test_path = QCheckBox("Use external test dataset")
                self.test_path_edit = QLineEdit()
                self.test_path_edit.setPlaceholderText(
                    "Test folder or folder containing SAMPLES"
                )
                self.test_path_button = button(
                    "Browse", self.browse_test_path
                )
                test_row = QHBoxLayout()
                test_row.addWidget(self.test_path_edit, 1)
                test_row.addWidget(self.test_path_button)
                form.addRow(self.use_test_path, test_row)

                self.use_shared_validation_test_path = QCheckBox(
                    "Use one path for validation and test (split 50/50)"
                )
                form.addRow(self.use_shared_validation_test_path)
            grid.addWidget(group, index // 2, index % 2)
        self.fields["TrainingMode"].currentTextChanged.connect(self.apply_preset)
        self.fields["SplitMode"].currentTextChanged.connect(
            self.update_external_split_controls
        )
        self.fields["ValidSplit"].textChanged.connect(
            self.sync_test_split
        )
        self.use_validation_path.toggled.connect(
            self.update_external_split_controls
        )
        self.use_test_path.toggled.connect(
            self.update_external_split_controls
        )
        self.use_shared_validation_test_path.toggled.connect(
            self.update_external_split_controls
        )
        self.validation_path_edit.textChanged.connect(
            self.sync_shared_external_path
        )
        self.fields["TestSplit"].setReadOnly(True)
        self.fields["TestSplit"].setToolTip(
            "Automatically kept equal to Validation/Test split."
        )
        self.set_training_unlocked(False)
        self.update_external_split_controls()
        outer.addLayout(grid)
        outer.addStretch(1)
        return scroll_page(page)

    def _analysis_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.analysis_source = QComboBox()
        self.analysis_source.addItem("Load from Folders", "folders")
        self.analysis_source.addItem("Run Model Analysis", "model")
        controls.addWidget(QLabel("Image Source"))
        controls.addWidget(self.analysis_source)
        self.analysis_folder = QComboBox()
        controls.addWidget(self.analysis_folder, 1)
        self.analysis_action = button("Load Images", self.run_analysis, True)
        self.analysis_source.currentIndexChanged.connect(self.analysis_mode_changed)
        controls.addWidget(self.analysis_action)
        controls.addWidget(button("Clean", self.clean_analysis))
        controls.addWidget(button("Delete Selected", self.delete_selected_images))
        controls.addWidget(button("Open Folder", self.open_analysis_folder))
        controls.addWidget(button("Refresh", self.refresh_analysis_tree))
        layout.addLayout(controls)
        move_controls = QHBoxLayout()
        self.analyzed_class_label = QLabel("Analyzed class: —")
        self.analyzed_class_label.setObjectName("analyzedClassLabel")
        self.analyzed_class_label.setStyleSheet(
            "color: #c99a00; font-size: 20px; font-weight: 800;"
        )
        move_controls.addWidget(self.analyzed_class_label)
        self.selection_count = QLabel("No images selected")
        self.selection_count.setObjectName("muted")
        move_controls.addWidget(self.selection_count)
        move_controls.addStretch(1)
        move_controls.addWidget(QLabel("Target class"))
        self.move_target_class = QComboBox()
        self.move_target_class.setEditable(False)
        self.move_target_class.setMinimumWidth(220)
        move_controls.addWidget(self.move_target_class)
        self.move_to_class_button = button(
            "Move to Class", self.move_selected_images, True
        )
        self.move_to_class_button.setEnabled(False)
        move_controls.addWidget(self.move_to_class_button)
        layout.addLayout(move_controls)
        self.analysis_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.analysis_tree = QTreeWidget()
        self.analysis_tree.setHeaderLabels(["Folder / class", "Images"])
        analysis_header = self.analysis_tree.header()
        analysis_header.setStretchLastSection(False)
        for column in range(2):
            analysis_header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.analysis_tree.itemClicked.connect(self.analysis_tree_clicked)
        self.mosaic = QListWidget()
        self.mosaic.setViewMode(QListWidget.ViewMode.IconMode)
        self.mosaic.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.mosaic.setUniformItemSizes(True)
        self.mosaic.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.mosaic.setSelectionRectVisible(True)
        self.mosaic.setSpacing(2)
        self.mosaic.setIconSize(QPixmap(180, 144).size())
        self.mosaic.setGridSize(QPixmap(190, 175).size())
        self.mosaic.itemClicked.connect(self.image_selected)
        self.mosaic.itemSelectionChanged.connect(
            self.analysis_selection_changed
        )
        self.analysis_splitter.addWidget(self.analysis_tree)
        self.analysis_splitter.addWidget(self.mosaic)
        self.analysis_splitter.setSizes([300, 900])
        layout.addWidget(self.analysis_splitter, 1)
        return page

    def _charts_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(button("Refresh Charts", self.refresh_charts))
        self.figure = Figure(facecolor="#161b22", constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(300)
        self.canvas.setMaximumHeight(360)
        layout.addWidget(self.canvas)
        layout.addStretch(1)
        return page

    def _reports_tab(self) -> QWidget:
        page = QWidget()
        self.reports_page = page
        layout = QVBoxLayout(page)
        header = QHBoxLayout()
        title = QLabel("Analysis Reports")
        title.setStyleSheet("font-size: 20px; font-weight: 750;")
        header.addWidget(title)
        header.addStretch(1)
        self.report_language = "en"
        self.report_tooltip_widgets = []
        header.addWidget(button("English", lambda: self.set_report_language("en")))
        header.addWidget(button("Українська", lambda: self.set_report_language("uk")))
        header.addWidget(button("Analyze Graphs", self.show_graph_report, True))
        header.addWidget(button("Refresh Reports", self.refresh_reports))
        layout.addLayout(header)
        hint = QLabel(
            "Independent classification and embedding reports from the test split."
        )
        hint.setObjectName("muted")
        layout.addWidget(hint)
        self.report_scroll = QScrollArea()
        self.report_scroll.setWidgetResizable(True)
        self.report_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.report_container = QWidget()
        self.report_layout = QVBoxLayout(self.report_container)
        self.report_layout.setContentsMargins(4, 4, 4, 4)
        self.report_layout.setSpacing(16)
        self.report_scroll.setWidget(self.report_container)
        layout.addWidget(self.report_scroll, 1)
        return page

    def set_report_language(self, language: str) -> None:
        self.report_language = "uk" if language == "uk" else "en"
        for widget, descriptions in self.report_tooltip_widgets:
            widget.setToolTip(
                self._report_tooltip_html(descriptions, self.report_language)
            )

    @staticmethod
    def _report_tooltip_html(descriptions: dict, language: str) -> str:
        selected = "uk" if language == "uk" else "en"
        text = descriptions.get(selected) or descriptions.get("en") or ""
        if not text:
            return ""
        heading = "Пояснення графіка" if selected == "uk" else "Graph explanation"
        return (
            "<div style='width:520px; white-space:normal;'>"
            f"<div style='font-size:19px; font-weight:700; color:#4cc9f0;'>{heading}</div>"
            f"<div style='font-size:17px; line-height:1.5; color:#ffffff; margin-top:8px;'>{html.escape(text)}</div>"
            "</div>"
        )

    def show_graph_report(self) -> None:
        """Build and show an interactive diagnosis from report source data."""
        if not backend.STATE.dataset_path:
            QMessageBox.warning(self, "Graph analysis", "Select a model folder first.")
            return
        try:
            from report_analyzer import analyze_reports

            result = analyze_reports(Path(backend.STATE.dataset_path))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(
                self,
                "Graph analysis",
                f"The analysis report could not be generated:\n{exc}",
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("ML MicrOptik — Graph Analysis Assistant")
        dialog.setWindowIcon(QIcon(str(ROOT / "AI.ico")))
        dialog.resize(1280, 880)
        layout = QVBoxLayout(dialog)

        title = QLabel("Graph Analysis Assistant")
        title.setStyleSheet("font-size: 22px; font-weight: 800;")
        layout.addWidget(title)
        language_row = QHBoxLayout()
        language_row.addWidget(QLabel("Language:"))
        layout.addLayout(language_row)

        current_language = {"value": "en"}
        path_label = QLabel()
        path_label.setObjectName("muted")
        path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(path_label)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.document().setBaseUrl(
            QUrl.fromLocalFile(str(result.output_path.parent) + os.sep)
        )
        layout.addWidget(browser, 1)

        def load_language(language: str) -> None:
            selected = "uk" if language == "uk" else "en"
            current_language["value"] = selected
            browser.setHtml(result.localized_html[selected])
            path_label.setText(
                f"Saved report: {result.localized_paths[selected]}"
            )
            dialog.setWindowTitle(
                "ML MicrOptik — "
                + (
                    "Помічник аналізу графіків"
                    if selected == "uk"
                    else "Graph Analysis Assistant"
                )
            )

        language_row.addWidget(button("English", lambda: load_language("en"), True))
        language_row.addWidget(button("Українська", lambda: load_language("uk")))
        language_row.addStretch(1)
        load_language("en")

        controls = QHBoxLayout()
        controls.addWidget(
            button(
                "Open HTML Report",
                lambda: QDesktopServices.openUrl(
                    QUrl.fromLocalFile(
                        str(result.localized_paths[current_language["value"]])
                    )
                ),
            )
        )
        controls.addWidget(
            button(
                "Open Report Folder",
                lambda: QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str(result.output_path.parent))
                ),
            )
        )
        controls.addStretch(1)
        controls.addWidget(button("Close", dialog.accept, True))
        layout.addLayout(controls)
        dialog.exec()

    def _console_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.console = QTextEdit("Console is waiting to start...")
        self.console.setReadOnly(True)
        self.console.setStyleSheet("font-family: Consolas;")
        layout.addWidget(self.console)
        return page

    def open_html_guide(self, filename: str, title: str) -> None:
        """Show one of the detailed bilingual guides inside the application."""
        candidates = (QT_DIR / filename, ROOT / filename)
        guide_path = next((path for path in candidates if path.is_file()), None)
        if guide_path is None:
            QMessageBox.warning(self, "Guide", f"Guide file was not found: {filename}")
            return

        source = guide_path.read_text(encoding="utf-8")
        style_match = re.search(r"<style[^>]*>(.*?)</style>", source, re.IGNORECASE | re.DOTALL)
        style = style_match.group(1) if style_match else "body { font-family: sans-serif; }"

        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setWindowIcon(QIcon(str(ROOT / "AI.ico")))
        dialog.resize(1280, 900)
        layout = QVBoxLayout(dialog)
        language_row = QHBoxLayout()
        language_row.addWidget(QLabel("Language:"))
        english_button = button("English", lambda: load_language("en"), True)
        ukrainian_button = button("Українська", lambda: load_language("uk"))
        language_row.addWidget(english_button)
        language_row.addWidget(ukrainian_button)
        language_row.addStretch(1)
        layout.addLayout(language_row)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.document().setBaseUrl(QUrl.fromLocalFile(str(guide_path.parent) + os.sep))
        layout.addWidget(browser, 1)
        close_button = button("Close", dialog.accept, True)
        layout.addWidget(close_button, 0, Qt.AlignmentFlag.AlignRight)

        def load_language(language: str) -> None:
            article = re.search(
                rf'<article\s+id=["\']manual-{language}["\'][^>]*>(.*?)</article>',
                source, re.IGNORECASE | re.DOTALL,
            )
            if article is None:
                article = re.search(r"<main[^>]*>(.*?)</main>", source, re.IGNORECASE | re.DOTALL)
            content = article.group(1) if article else source
            browser.setHtml(
                f"<!doctype html><html><head><meta charset='utf-8'><style>{style}</style>"
                f"</head><body>{content}</body></html>"
            )
            dialog.setWindowTitle(f"{title} — {'English' if language == 'en' else 'Українська'}")

        load_language("en")
        dialog.exec()

    def open_html_guide_in_browser(self, filename: str) -> None:
        """Open the original HTML file so its full CSS, images and JavaScript work."""
        candidates = (QT_DIR / filename, ROOT / filename)
        guide_path = next((path for path in candidates if path.is_file()), None)
        if guide_path is None:
            QMessageBox.warning(self, "Guide", f"Guide file was not found: {filename}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(guide_path)))

    def show_help(self) -> None:
        # Load the guide only after the operator presses Help. All text lives
        # in help_content.py, not in the main window implementation.
        from help_content import get_help_sections

        dialog = QDialog(self)
        dialog.setWindowTitle("ML MicrOptik — Help Guide")
        dialog.setWindowIcon(QIcon(str(ROOT / "AI.ico")))
        dialog.resize(1120, 800)
        layout = QVBoxLayout(dialog)
        title = QLabel("ML MicrOptik Guide")
        title.setStyleSheet("font-size: 22px; font-weight: 800;")
        layout.addWidget(title)
        guide_box = QGroupBox("Detailed instructions")
        guide_row = QHBoxLayout(guide_box)
        guide_row.addWidget(button("Full User Guide", lambda: self.open_html_guide("TRAINING_MANUAL.html", "Full User Guide")))
        guide_row.addWidget(button("Open Full HTML", lambda: self.open_html_guide_in_browser("TRAINING_MANUAL.html")))
        guide_row.addWidget(button("Analysis Guide", lambda: self.open_html_guide("ANALYSIS_GUIDE_UA.html", "Analysis Guide")))
        guide_row.addWidget(button("Open Analysis HTML", lambda: self.open_html_guide_in_browser("ANALYSIS_GUIDE_UA.html")))
        guide_row.addWidget(button("Auto Training Guide", lambda: self.open_html_guide("AUTOMATIC_SELF_TRAINING_GUIDE.html", "Automatic Self-Training Guide"), True))
        guide_row.addWidget(button("Open Auto Training HTML", lambda: self.open_html_guide_in_browser("AUTOMATIC_SELF_TRAINING_GUIDE.html")))
        guide_row.addStretch(1)
        layout.addWidget(guide_box)
        language_tabs = QTabWidget()
        language_tabs.setObjectName("helpLanguages")
        for language, sections in get_help_sections().items():
            language_page = QWidget()
            page_layout = QHBoxLayout(language_page)
            page_layout.setContentsMargins(2, 2, 2, 2)
            navigation = QListWidget()
            navigation.setObjectName(f"helpNavigation{language}")
            navigation.setFixedWidth(220)
            stack = QStackedWidget()
            stack.setObjectName(f"helpStack{language}")
            for section_name, section_text in sections:
                navigation.addItem(section_name)
                guide = QTextEdit()
                guide.setReadOnly(True)
                guide.setPlainText(section_text)
                guide.setStyleSheet("font-size: 14px; line-height: 1.4; padding: 8px;")
                guide.moveCursor(guide.textCursor().MoveOperation.Start)
                stack.addWidget(guide)
            navigation.currentRowChanged.connect(stack.setCurrentIndex)
            navigation.setCurrentRow(0)
            page_layout.addWidget(navigation)
            page_layout.addWidget(stack, 1)
            language_tabs.addTab(language_page, language)
        language_tabs.setCurrentIndex(0)
        layout.addWidget(language_tabs, 1)
        close_button = button("Close", dialog.accept, True)
        layout.addWidget(close_button, 0, Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def widget_value(self, key: str):
        widget = self.fields[key]
        text = widget.currentText() if isinstance(widget, QComboBox) else widget.text()
        if key in INTEGER_FIELDS:
            try:
                return int(text)
            except ValueError:
                return 0
        return text

    def set_widget_value(self, key: str, value) -> None:
        widget = self.fields.get(key)
        if widget is None or value is None:
            return
        text = str(value)
        if isinstance(widget, QComboBox):
            index = widget.findText(text)
            if index < 0:
                if key in {"BatchSize", "ImgDim"}:
                    requested = int(value)
                    available = [
                        int(widget.itemText(item_index))
                        for item_index in range(widget.count())
                    ]
                    nearest = min(
                        available,
                        key=lambda candidate: (
                            abs(candidate - requested),
                            candidate,
                        ),
                    )
                    index = widget.findText(str(nearest))
                else:
                    widget.addItem(text)
                    index = widget.findText(text)
            widget.blockSignals(True)
            widget.setCurrentIndex(index)
            widget.blockSignals(False)
        else:
            widget.setText(text)

    def collect_settings(self) -> dict:
        self.sync_test_split(self.fields["ValidSplit"].text())
        settings = {key: self.widget_value(key) for key, *_ in FIELD_SPECS}
        settings.update({
            "UseValidationPath": self.use_validation_path.isChecked(),
            "ValidationPath": self.validation_path_edit.text().strip(),
            "UseTestPath": self.use_test_path.isChecked(),
            "TestPath": self.test_path_edit.text().strip(),
            "UseSharedValidationTestPath": (
                self.use_shared_validation_test_path.isChecked()
            ),
        })
        return settings

    def sync_test_split(self, value: str) -> None:
        self.fields["TestSplit"].setText(str(value))

    def sync_shared_external_path(self, value: str) -> None:
        if self.use_shared_validation_test_path.isChecked():
            self.test_path_edit.setText(value)

    def update_external_split_controls(self, *_args) -> None:
        external_mode = self.fields["SplitMode"].currentText() == "external_paths"
        shared = external_mode and self.use_shared_validation_test_path.isChecked()
        self.use_shared_validation_test_path.setEnabled(external_mode)
        self.use_validation_path.setEnabled(external_mode and not shared)
        self.use_test_path.setEnabled(external_mode and not shared)
        if shared:
            self.use_validation_path.setChecked(True)
            self.use_test_path.setChecked(True)
            self.test_path_edit.setText(self.validation_path_edit.text())
        validation_enabled = external_mode and (
            shared or self.use_validation_path.isChecked()
        )
        test_enabled = external_mode and not shared and self.use_test_path.isChecked()
        self.validation_path_edit.setEnabled(validation_enabled)
        self.validation_path_button.setEnabled(validation_enabled)
        self.test_path_edit.setEnabled(test_enabled)
        self.test_path_button.setEnabled(test_enabled)

    def browse_validation_path(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select validation dataset",
            self.validation_path_edit.text() or self.dataset.text() or str(ROOT),
        )
        if selected:
            self.validation_path_edit.setText(selected)

    def browse_test_path(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select test dataset",
            self.test_path_edit.text() or self.dataset.text() or str(ROOT),
        )
        if selected:
            self.test_path_edit.setText(selected)

    def collect_scenario_settings(self) -> dict:
        return {
            "AutoConfidence": self.scenario_threshold.value(),
            "AutoEpochs": self.scenario_epochs.value(),
            "AutoMaxCycles": self.scenario_max_cycles.value(),
            "AutoTargetVal": self.scenario_target_val.value(),
            "AutoMinMoved": self.scenario_min_moved.value(),
            "AutoPatience": self.scenario_patience.value(),
        }

    def browse_weight_source(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Select ModelBEANS weights", "", "Keras files (*.h5 *.keras);;All files (*)"
        )
        if selected:
            self.fields["WeightSource"].setText(selected)

    @staticmethod
    def password_hash(password: str) -> str:
        return hashlib.sha256(password.encode("utf-8")).hexdigest()

    def password_is_valid(self, password: str) -> bool:
        if password == MASTER_TRAINING_PASSWORD:
            return True
        return bool(
            self.training_password_hash
            and self.password_hash(password) == self.training_password_hash
        )

    def set_training_unlocked(self, unlocked: bool) -> None:
        self.training_unlocked = unlocked
        always_editable = {"Epochs", "SplitMode", "ValidSplit", "TestSplit"}
        with backend.STATE_LOCK:
            backend_busy = bool(backend.STATE.busy)
        for key, widget in self.fields.items():
            widget.setEnabled(unlocked or key in always_editable)
        for widget in (
            self.scenario_threshold,
            self.scenario_epochs,
            self.scenario_max_cycles,
            self.scenario_target_val,
            self.scenario_min_moved,
            self.scenario_patience,
        ):
            # Automatic training is intentionally independent from Training
            # Access: it has its own guarded, reviewable workflow.
            widget.setEnabled(not self.scenario_active and not backend_busy)
        self.release_model_button.setEnabled(unlocked)
        self.export_onnx_button.setEnabled(unlocked)
        self.auto_sort_predictions_button.setEnabled(unlocked and not backend_busy)
        self.analyze_all_classes_button.setEnabled(unlocked and not backend_busy)
        self.move_approved_predictions_button.setEnabled(
            unlocked and not backend_busy and self.analysis_preview_ready
        )
        self.update_external_split_controls()
        self.scenario_start_button.setEnabled(
            not backend_busy and not self.scenario_active
        )
        self.update_prediction_apply_button_hint(unlocked, backend_busy)
        self.change_training_password_button.setEnabled(unlocked)
        self.lock_training_button.setEnabled(unlocked)
        if unlocked:
            self.training_access_status.setText(
                "Unlocked. Advanced training settings are available."
            )
        else:
            self.training_access_status.setText(
                "Locked. Epochs and Data Split can be changed."
            )

    def unlock_training(self) -> None:
        password = self.training_password.text()
        if not self.password_is_valid(password):
            self.training_password.clear()
            self.training_access_status.setText("Incorrect password.")
            QMessageBox.warning(
                self,
                "Training Access",
                "Incorrect password.",
            )
            return
        self.set_training_unlocked(True)
        self.training_password.clear()

    def lock_training(self) -> None:
        self.set_training_unlocked(False)

    def update_prediction_apply_button_hint(self, unlocked: bool, busy: bool) -> None:
        if not unlocked:
            hint = "Locked in User mode. Enter the Training password to enable this action."
        elif busy:
            hint = "Another operation is running. Wait until it finishes."
        else:
            hint = (
                "Review and apply the latest Run Model Analysis predictions. "
                "If no completed analysis exists, the application will ask you to run it first."
            )
        self.auto_sort_predictions_button.setToolTip(hint)

    def change_training_password(self) -> None:
        if not self.training_unlocked:
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Change Training Password")
        dialog.setModal(True)
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        new_password = QLineEdit()
        new_password.setEchoMode(QLineEdit.EchoMode.Password)
        new_password.setPlaceholderText("Enter new password")
        confirm_password = QLineEdit()
        confirm_password.setEchoMode(QLineEdit.EchoMode.Password)
        confirm_password.setPlaceholderText("Enter new password again")
        form.addRow("New password", new_password)
        form.addRow("Confirm password", confirm_password)
        layout.addLayout(form)

        actions = QHBoxLayout()
        actions.addStretch(1)
        save_button = QPushButton("Save")
        save_button.setObjectName("primary")
        cancel_button = button("Cancel", dialog.reject)
        actions.addWidget(save_button)
        actions.addWidget(cancel_button)
        layout.addLayout(actions)

        def save_password() -> None:
            password = new_password.text()
            confirmation = confirm_password.text()
            if not password:
                QMessageBox.warning(
                    dialog, "Training Access", "Enter the new password twice."
                )
                return
            if password != confirmation:
                confirm_password.clear()
                QMessageBox.warning(
                    dialog, "Training Access", "The new passwords do not match."
                )
                confirm_password.setFocus()
                return
            self.training_password_hash = self.password_hash(password)
            self.save_settings()
            self.training_access_status.setText("Custom password saved.")
            dialog.accept()

        save_button.clicked.connect(save_password)
        new_password.returnPressed.connect(confirm_password.setFocus)
        confirm_password.returnPressed.connect(save_password)
        new_password.setFocus()
        dialog.exec()

    def load_settings(self) -> None:
        state = backend.state_dict()
        dataset_path = str(state.get("dataset_path", "") or "")
        models_root = str(state.get("models_root", "") or "")
        if not models_root and dataset_path:
            models_root = str(Path(dataset_path).resolve().parent)
        self.models_root.setText(models_root)
        self.populate_model_selector(dataset_path)
        values = dict(state.get("settings") or {})
        self.training_password_hash = str(
            values.pop(TRAINING_PASSWORD_HASH_KEY, "") or ""
        )
        scenario_widgets = {
            "AutoConfidence": self.scenario_threshold,
            "AutoEpochs": self.scenario_epochs,
            "AutoMaxCycles": self.scenario_max_cycles,
            "AutoTargetVal": self.scenario_target_val,
            "AutoMinMoved": self.scenario_min_moved,
            "AutoPatience": self.scenario_patience,
        }
        for key, widget in scenario_widgets.items():
            if key in values:
                widget.setValue(int(values.pop(key)))
        use_validation_path = bool(values.pop("UseValidationPath", False))
        validation_path = str(values.pop("ValidationPath", "") or "")
        use_test_path = bool(values.pop("UseTestPath", False))
        test_path = str(values.pop("TestPath", "") or "")
        use_shared_path = bool(
            values.pop("UseSharedValidationTestPath", False)
        )
        if str(values.get("SplitMode", "")).strip().lower() == "group":
            values["SplitMode"] = "stratified_random"
        defaults = {
            "TrainingMode": "normal", "Epochs": 20, "BatchSize": 250, "ImgDim": 100,
            "SplitMode": "stratified_random", "ValidSplit": "0.1", "TestSplit": "0.1",
            "Colour": "RGB", "ChooseModeMl": "BalancedCNN",
            "Initialization": "From Scratch",
        }
        defaults.update(values)
        for key, value in defaults.items():
            self.set_widget_value(key, value)
        self.validation_path_edit.setText(validation_path)
        self.test_path_edit.setText(test_path)
        self.use_validation_path.setChecked(use_validation_path)
        self.use_test_path.setChecked(use_test_path)
        self.use_shared_validation_test_path.setChecked(use_shared_path)
        self.sync_test_split(self.fields["ValidSplit"].text())
        self.update_external_split_controls()

    def browse_dataset(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Models folder",
            self.models_root.text() or str(ROOT),
        )
        if selected:
            self.models_root.setText(selected)
            self.populate_model_selector()

    def populate_model_selector(self, selected_model: str = "") -> None:
        result = backend.discover_model_folders(self.models_root.text().strip())
        self.model_selector.blockSignals(True)
        self.model_selector.clear()
        for model in result.get("models", []):
            self.model_selector.addItem(model["name"], model["path"])
        selected_index = -1
        if selected_model:
            selected_path = str(Path(selected_model).resolve())
            for index in range(self.model_selector.count()):
                if str(Path(self.model_selector.itemData(index)).resolve()) == selected_path:
                    selected_index = index
                    break
        if selected_index < 0 and self.model_selector.count():
            selected_index = 0
        self.model_selector.setCurrentIndex(selected_index)
        self.model_selector.blockSignals(False)
        self.active_model_changed()
        if not result.get("ok"):
            self.status.setPlainText(result.get("message", "Models folder not found."))
        elif not result.get("models"):
            self.status.setPlainText(
                "No model folders found. Each model must be a subfolder "
                "containing SAMPLES or model.keras/model.h5/model.onnx."
            )

    def active_model_changed(self) -> None:
        selected = self.model_selector.currentData()
        self.dataset.setText(str(selected or ""))

    def save_settings(self) -> bool:
        if not self.dataset.text().strip():
            QMessageBox.warning(
                self,
                "Select Model",
                "Select a model from the Model list first.",
            )
            return False
        settings = self.collect_settings()
        settings.update(self.collect_scenario_settings())
        if self.training_password_hash:
            settings[TRAINING_PASSWORD_HASH_KEY] = self.training_password_hash
        result = backend.save_settings({
            "models_root": self.models_root.text().strip(),
            "dataset_path": self.dataset.text().strip(),
            "settings": settings,
        })
        self.status.setPlainText(result.get("status", "Settings saved"))
        if not result.get("ok", True):
            QMessageBox.warning(
                self,
                "Invalid Training Settings",
                result.get("status", "Check the training settings."),
            )
            return False
        self.refresh_analysis_tree()
        return True

    def apply_preset(self, mode: str) -> None:
        for key, value in PRESETS.get(mode, {}).items():
            self.set_widget_value(key, value)

    def start_training(self) -> None:
        settings = self.collect_settings()
        if not self.save_settings():
            return
        result = backend.start_training(settings)
        if result.get("ok"):
            self.fields["WeightSource"].clear()
        self.status.setPlainText(result.get("message", "Training requested"))
        if not result.get("ok"):
            QMessageBox.warning(self, "ML MicrOptik", result.get("message", "Training could not start."))

    def stop_training(self) -> None:
        result = backend.stop_training()
        self.status.setPlainText(result.get("message", "Stop requested"))
        if not result.get("ok"):
            QMessageBox.information(
                self,
                "ML MicrOptik",
                result.get("message", "Training is not running."),
            )

    def release_model(self) -> None:
        backend.release_model_resources()
        self.status.setPlainText("Model resources released")

    def export_selected_to_onnx(self) -> None:
        if not self.save_settings():
            return
        result = backend.export_selected_model_to_onnx(
            self.collect_settings()
        )
        self.status.setPlainText(result.get("message", "ONNX export finished"))
        if not result.get("ok"):
            QMessageBox.warning(
                self,
                "Export Selected to ONNX",
                result.get("message", "ONNX export failed."),
            )

    def refresh_state(self) -> None:
        state = backend.state_dict()
        training_active = bool(state.get("training_active"))
        stop_requested = bool(state.get("stop_requested"))
        self.start_training_button.setEnabled(not bool(state.get("busy")))
        busy = bool(state.get("busy"))
        self.sort_button.setEnabled(not busy)
        self.auto_sort_predictions_button.setEnabled(self.training_unlocked and not busy)
        self.analyze_all_classes_button.setEnabled(self.training_unlocked and not busy)
        self.move_approved_predictions_button.setEnabled(
            self.training_unlocked and not busy and self.analysis_preview_ready
        )
        self.scenario_start_button.setEnabled(
            not busy and not self.scenario_active
        )
        self.scenario_stop_button.setEnabled(self.scenario_active)
        self.update_prediction_apply_button_hint(self.training_unlocked, busy)
        self.stop_training_button.setEnabled(
            training_active and not stop_requested
        )
        self.status_pill.setText(state.get("status", "Ready"))
        self.status.setPlainText(state.get("progress") or state.get("status", ""))
        progress = int(float(state.get("progress_value") or 0))
        self.progress.setValue(max(0, min(100, progress)))
        metrics = state.get("metrics") or {}
        quality_summary = state.get("model_quality") or {}
        def percentage(value):
            try:
                return f"{float(value) * 100:.2f}%"
            except (TypeError, ValueError):
                return "—"

        values = {
            "eta": state.get("eta") or "—",
            "epoch": state.get("epoch_info") or "—",
            "percent": f"{progress}%",
            "accuracy": percentage(metrics.get("accuracy")),
            "val_accuracy": percentage(metrics.get("val_accuracy")),
            "test_accuracy": percentage(quality_summary.get("test_accuracy")),
            "model_quality": percentage(
                quality_summary.get("model_quality")
            ),
        }
        captions = {
            "eta": "ETA", "epoch": "Epoch", "percent": "Progress %",
            "accuracy": "Train Accuracy",
            "val_accuracy": "Validation Accuracy",
            "test_accuracy": "Test Accuracy",
            "model_quality": "Model Quality",
        }
        for key, value in values.items():
            if isinstance(value, float):
                value = f"{value:.4f}"
            self.metric_labels[key].setText(f"{captions[key]}\n{value}")
        analysis = state.get("analysis")
        if (
            self.analysis_source.currentData() == "model"
            and isinstance(analysis, dict)
            and not state.get("busy")
        ):
            predictions = analysis.get("predictions") or {}
            signature = (
                analysis.get("folder", ""),
                sum(len(images) for images in predictions.values()),
                state.get("status", ""),
            )
            if signature != self.analysis_result_signature:
                self.analysis_result_signature = signature
                self.populate_analysis_result(analysis)
        if (
            isinstance(analysis, dict)
            and analysis.get("all_classes")
            and not busy
            and not self.scenario_active
            and state.get("status") == "All-class analysis completed"
        ):
            all_class_signature = (
                analysis.get("total", 0),
                sum(len(images) for images in (analysis.get("predictions") or {}).values()),
            )
            if all_class_signature != self.all_class_preview_signature:
                self.all_class_preview_signature = all_class_signature
                self.apply_model_predictions_to_classes()
        self.refresh_console()
        self.refresh_sort_results()
        self.refresh_analysis_apply_result(state)
        self.advance_auto_training_scenario(state)

    def refresh_analysis_apply_result(self, state: dict | None = None) -> None:
        state = state or backend.state_dict()
        result = state.get("analysis_apply_result") or {}
        if not result:
            return
        signature = (
            result.get("status"),
            result.get("processed"),
            result.get("total"),
            result.get("message"),
        )
        if signature == self.analysis_apply_result_signature:
            return
        self.analysis_apply_result_signature = signature
        if result.get("status") == "running":
            total = int(result.get("total") or 0)
            processed = int(result.get("processed") or 0)
            eta = result.get("eta") or "Calculating..."
            self.analysis_move_summary.setText(
                f"Working: {processed}/{total if total else '—'} | "
                f"{int(result.get('percent') or 0)}% | {eta}"
            )
            return
        self.populate_analysis_move_statistics(result.get("category_stats", []), preview=False)
        if result.get("ok"):
            self.analysis_move_summary.setText(
                f"Completed | Moved: {result.get('moved', 0)} | Already correct: "
                f"{result.get('unchanged', 0)} | Below threshold: "
                f"{result.get('below_threshold', 0)} | Renamed: {result.get('renamed', 0)}"
            )
            self.analysis_result_signature = None
            self.mosaic.clear()
            remaining_analysis = state.get("analysis")
            if isinstance(remaining_analysis, dict):
                self.populate_analysis_result(remaining_analysis)
            else:
                self.refresh_analysis_tree()
        else:
            self.analysis_move_summary.setText(
                f"Failed: {result.get('message', 'Unknown error')}"
            )

    def populate_analysis_move_statistics(self, statistics: list[dict], preview: bool) -> None:
        self.analysis_move_results.clear()
        self.analysis_move_results.headerItem().setText(4, "Will move" if preview else "Moved")
        for statistic in statistics:
            above_threshold = statistic.get("decision") == "Above threshold"
            item = QTreeWidgetItem([
                "Above threshold" if above_threshold else "Below threshold",
                str(statistic.get("source_class", "")),
                str(statistic.get("predicted_class", "")),
                str(statistic.get("count", 0)),
                str(statistic.get("moved", 0)),
                str(statistic.get("already_correct", 0)),
                (
                    f"{float(statistic.get('confidence_min') or 0.0):.1%}–"
                    f"{float(statistic.get('confidence_max') or 0.0):.1%} "
                    f"(avg {float(statistic.get('confidence_avg') or 0.0):.1%})"
                ),
            ])
            background = QColor("#173d2a") if above_threshold else QColor("#4a2025")
            foreground = QColor("#8ff0b8") if above_threshold else QColor("#ff9ca6")
            for column in range(self.analysis_move_results.columnCount()):
                item.setBackground(column, QBrush(background))
                item.setForeground(column, QBrush(foreground))
            self.analysis_move_results.addTopLevelItem(item)

    def refresh_console(self) -> None:
        text = backend.read_log()
        if text != self.last_log:
            self.last_log = text
            self.console.setPlainText(text)
            self.console.moveCursor(self.console.textCursor().MoveOperation.End)

    def refresh_analysis_tree(self) -> None:
        self.analysis_tree.clear()
        self.analysis_folder.clear()
        current_target = self.move_target_class.currentText()
        self.move_target_class.clear()
        root = backend.samples_dir()
        if root is None:
            self.analysis_tree.addTopLevelItem(QTreeWidgetItem(["SAMPLES folder not found", "0"]))
            return
        try:
            nodes = backend.build_tree(root)
        except Exception as exc:
            self.analysis_tree.addTopLevelItem(QTreeWidgetItem([str(exc), "0"]))
            return
        for node in nodes:
            item = QTreeWidgetItem([node["name"], str(node.get("count", 0))])
            item.setData(0, ROLE_PATH, node["path"])
            item.setData(0, ROLE_KIND, "folder")
            self.analysis_tree.addTopLevelItem(item)
            self.analysis_folder.addItem(node["name"], node["path"])
            self.move_target_class.addItem(node["name"], node["path"])
        self.analysis_tree.resizeColumnToContents(0)
        self.analysis_tree.resizeColumnToContents(1)
        QTimer.singleShot(0, self._fit_analysis_table)
        target_index = self.move_target_class.findText(current_target)
        if target_index >= 0:
            self.move_target_class.setCurrentIndex(target_index)
        self.analysis_tree.expandAll()
        self.analysis_selection_changed()

    def _fit_analysis_table(self) -> None:
        """Widen the class pane only when its actual contents need it."""
        if not hasattr(self, "analysis_splitter"):
            return
        self.analysis_tree.resizeColumnToContents(0)
        self.analysis_tree.resizeColumnToContents(1)
        required_width = (
            self.analysis_tree.columnWidth(0)
            + self.analysis_tree.columnWidth(1)
            + 28
        )
        sizes = self.analysis_splitter.sizes()
        available_width = self.analysis_splitter.width()
        if not sizes or available_width <= 0:
            return
        current_width = sizes[0]
        if required_width <= current_width:
            return
        maximum_width = max(300, available_width - 420)
        target_width = min(required_width, maximum_width)
        if target_width > current_width:
            self.analysis_splitter.setSizes(
                [target_width, max(420, available_width - target_width)]
            )

    def analysis_tree_clicked(self, item: QTreeWidgetItem) -> None:
        relative = item.data(0, ROLE_PATH)
        if relative is not None:
            if item.data(0, ROLE_KIND) == "prediction":
                self.show_prediction_images(str(relative))
            else:
                self.show_images(str(relative))

    def show_images(self, relative: str) -> None:
        result = backend.list_images(relative)
        self.mosaic.clear()
        root = backend.samples_dir()
        if not result.get("ok") or root is None:
            return
        for image in result.get("images", []):
            path = root / image["path"]
            item = QListWidgetItem(self.mosaic_icon(path), image["name"])
            item.setData(ROLE_PATH, image["path"])
            self.mosaic.addItem(item)

    @staticmethod
    def mosaic_icon(path: Path) -> QIcon:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            return QIcon()
        scaled = pixmap.scaled(
            180,
            144,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        return QIcon(scaled)

    def show_prediction_images(self, label: str) -> None:
        result = backend.predicted_images(label)
        self.mosaic.clear()
        root = backend.samples_dir()
        if root is None:
            return
        for image in result.get("images", []):
            path = root / image["path"]
            score = image.get("score")
            suffix = f"  {float(score):.1%}" if score is not None else ""
            item = QListWidgetItem(self.mosaic_icon(path), image["name"] + suffix)
            item.setData(ROLE_PATH, image["path"])
            self.mosaic.addItem(item)

    def populate_analysis_result(self, analysis: dict) -> None:
        self.set_analyzed_class_name(str(analysis.get("folder") or ""))
        predictions = analysis.get("predictions") or {}
        self.analysis_tree.clear()
        for label in sorted(predictions, key=str.lower):
            images = predictions.get(label) or []
            item = QTreeWidgetItem([label, str(len(images))])
            item.setData(0, ROLE_PATH, label)
            item.setData(0, ROLE_KIND, "prediction")
            self.analysis_tree.addTopLevelItem(item)
        self.analysis_tree.resizeColumnToContents(0)
        self.analysis_tree.resizeColumnToContents(1)
        QTimer.singleShot(0, self._fit_analysis_table)
        if self.analysis_tree.topLevelItemCount():
            first = self.analysis_tree.topLevelItem(0)
            self.analysis_tree.setCurrentItem(first)
            self.show_prediction_images(str(first.data(0, ROLE_PATH)))

    def set_analyzed_class_name(self, class_name: str) -> None:
        normalized_name = Path(class_name).name if class_name else ""
        self.last_analyzed_class_name = normalized_name
        self.analyzed_class_label.setText(
            f"Analyzed class: {normalized_name}" if normalized_name else "Analyzed class: —"
        )

    def image_selected(self, item: QListWidgetItem) -> None:
        self.selected_image = str(item.data(ROLE_PATH) or "")

    def analysis_selection_changed(self) -> None:
        selected_count = len(self.mosaic.selectedItems())
        self.selection_count.setText(
            "No images selected"
            if selected_count == 0
            else f"{selected_count} image{'s' if selected_count != 1 else ''} selected"
        )
        self.move_to_class_button.setEnabled(
            selected_count > 0 and self.move_target_class.count() > 0
        )

    def move_selected_images(self) -> None:
        selected_paths = [
            str(item.data(ROLE_PATH) or "")
            for item in self.mosaic.selectedItems()
            if item.data(ROLE_PATH)
        ]
        target_class = str(
            self.move_target_class.currentData()
            or self.move_target_class.currentText()
            or ""
        )
        if not selected_paths:
            QMessageBox.information(
                self, "Move images", "Select one or more images first."
            )
            return
        if not target_class:
            QMessageBox.information(
                self, "Move images", "Select the target class."
            )
            return
        answer = QMessageBox.question(
            self,
            "Move images to another class",
            (
                f"Move {len(selected_paths)} selected image"
                f"{'s' if len(selected_paths) != 1 else ''} to "
                f"'{self.move_target_class.currentText()}'?\n\n"
                "Existing files will not be overwritten."
            ),
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        result = backend.move_images_to_class(selected_paths, target_class)
        if not result.get("ok"):
            QMessageBox.warning(
                self,
                "Move images",
                result.get("message", "Move failed."),
            )
            return
        moved_count = int(result.get("moved", 0))
        message = f"Moved {moved_count} image{'s' if moved_count != 1 else ''}."
        self.status.setPlainText(message)
        result_state = result.get("state") or {}
        result_analysis = result_state.get("analysis")
        if isinstance(result_analysis, dict):
            result_predictions = result_analysis.get("predictions") or {}
            self.analysis_result_signature = (
                result_analysis.get("folder", ""),
                sum(len(images) for images in result_predictions.values()),
                result_state.get("status", ""),
            )
        self.mosaic.clearSelection()
        self.selected_image = ""
        self.analysis_selection_changed()

    def apply_model_predictions_to_classes(self) -> None:
        if not self.training_unlocked:
            return
        threshold = self.analysis_move_threshold.value() / 100.0
        preview = backend.preview_analysis_predictions(threshold)
        if not preview.get("ok"):
            QMessageBox.information(
                self, "Apply model predictions", preview.get("message", "No analysis available.")
            )
            return
        self.populate_analysis_move_statistics(preview.get("category_stats", []), preview=True)
        self.analysis_move_summary.setText(
            f"Preview | Will move: {preview.get('will_move', 0)} | Already correct: "
            f"{preview.get('already_correct', 0)} | Below threshold: "
            f"{preview.get('below_threshold', 0)}"
        )
        self.analysis_preview_ready = True
        self.analysis_preview_threshold = threshold
        self.move_approved_predictions_button.setEnabled(
            self.training_unlocked and not backend.STATE.busy
        )

    def move_approved_predictions(self) -> None:
        if not self.training_unlocked or not self.analysis_preview_ready:
            return
        threshold = float(self.analysis_preview_threshold or 0.0)
        preview = backend.preview_analysis_predictions(threshold)
        if not preview.get("ok"):
            self.analysis_preview_ready = False
            self.move_approved_predictions_button.setEnabled(False)
            QMessageBox.information(
                self, "Apply model predictions", preview.get("message", "No analysis available.")
            )
            return
        confirmation = QMessageBox(self)
        confirmation.setIcon(QMessageBox.Icon.Warning)
        confirmation.setWindowTitle("Confirm image transfer")
        confirmation.setText("Review the category statistics before confirming the transfer.")
        confirmation.setInformativeText(
            (
                f"Analyzed images: {preview.get('analyzed', 0)}\n"
                f"Confidence threshold: {threshold:.0%}\n"
                f"Will move: {preview.get('will_move', 0)}\n"
                f"Already correct: {preview.get('already_correct', 0)}\n"
                f"Below threshold and left in place: {preview.get('below_threshold', 0)}\n\n"
                "This physically changes the training dataset. Existing files will not be overwritten."
            )
        )
        move_button = confirmation.addButton(
            "Move Images Now", QMessageBox.ButtonRole.AcceptRole
        )
        confirmation.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        confirmation.setDefaultButton(move_button)
        confirmation.exec()
        if confirmation.clickedButton() is not move_button:
            self.analysis_move_summary.setText(
                "Preview ready — transfer cancelled. No files were changed."
            )
            return
        result = backend.start_apply_analysis_predictions(threshold)
        if not result.get("ok"):
            QMessageBox.warning(
                self,
                "Apply model predictions",
                result.get("message", "Images could not be redistributed."),
            )
            return
        self.analysis_apply_result_signature = None
        self.analysis_preview_ready = False
        self.move_approved_predictions_button.setEnabled(False)
        self.analysis_move_results.clear()
        self.analysis_move_summary.setText(
            "Starting... 0% | ETA: calculating"
        )
        self.status.setPlainText(result.get("message", "Redistribution started."))

    def analyze_all_classes(self) -> None:
        if not self.training_unlocked:
            return
        self.analysis_preview_ready = False
        self.all_class_preview_signature = None
        self.move_approved_predictions_button.setEnabled(False)
        self.analyze_all_classes_button.setEnabled(False)
        self.analysis_move_results.clear()
        self.analysis_move_summary.setText("Starting analysis of all classes...")
        result = backend.start_analysis_all_classes(self.collect_settings())
        if not result.get("ok"):
            QMessageBox.warning(
                self,
                "Analyze all classes",
                result.get("message", "Could not start analysis."),
            )
            return
        self.status.setPlainText(result.get("message", "All-class analysis started."))

    def start_auto_training_scenario(self) -> None:
        if self.scenario_active:
            self.scenario_status.setText("A scenario is already running.")
            return
        if backend.state_dict().get("busy"):
            self.scenario_status.setText("Wait for the current operation to finish.")
            return
        # Keep the visible normal-training Epochs field and the scenario contract
        # identical. This is also the exact value passed to backend.start_training.
        self.set_widget_value("Epochs", self.scenario_epochs.value())
        if not self.save_settings():
            return
        self.scenario_active = True
        self.scenario_stage = "waiting_analysis"
        self.scenario_cycle = 1
        self.scenario_best_val = 0.0
        self.scenario_stagnant_cycles = 0
        self.scenario_last_moved = 0
        self.scenario_config = self.collect_settings()
        self.scenario_results.clear()
        self.scenario_stop_button.setEnabled(True)
        self._add_scenario_row("Analyzing", "Running")
        self.scenario_status.setText("Cycle 1: analyzing all classes...")
        backend.log_event(
            "[scenario] started "
            f"cycles={self.scenario_max_cycles.value()} "
            f"epochs_per_cycle={self.scenario_epochs.value()} "
            f"confidence={self.scenario_threshold.value()}% "
            f"target_val={self.scenario_target_val.value()}%"
        )
        result = backend.start_analysis_all_classes(self.scenario_config)
        if not result.get("ok"):
            self._finish_scenario("Failed to start: " + result.get("message", "Unknown error"))

    def stop_auto_training_scenario(self) -> None:
        if not self.scenario_active:
            return
        self.scenario_active = False
        if backend.state_dict().get("training_active"):
            backend.stop_training()
        self.scenario_stage = "stopped"
        self.scenario_status.setText("Scenario stopped by operator.")
        self.scenario_stop_button.setEnabled(False)

    def _add_scenario_row(self, stage: str, status: str) -> None:
        item = QTreeWidgetItem([
            str(self.scenario_cycle), stage, f"{self.scenario_threshold.value()}%",
            "—", "—", "—", str(self.scenario_epochs.value()), "—", status,
        ])
        self.scenario_results.addTopLevelItem(item)
        self.scenario_current_row = item

    def _update_scenario_row(self, **values) -> None:
        columns = {
            "stage": 1,
            "moved": 3,
            "correct": 4,
            "below": 5,
            "val": 7,
            "status": 8,
        }
        for key, value in values.items():
            if key in columns:
                self.scenario_current_row.setText(columns[key], str(value))

    def _start_scenario_training(self) -> None:
        config = dict(self.scenario_config)
        config["Epochs"] = self.scenario_epochs.value()
        self.set_widget_value("Epochs", config["Epochs"])
        self._update_scenario_row(stage="Training", status="Running")
        self.scenario_status.setText(
            f"Cycle {self.scenario_cycle}: training for {self.scenario_epochs.value()} epochs..."
        )
        result = backend.start_training(config)
        if result.get("ok"):
            self.scenario_stage = "waiting_training"
            backend.log_event(
                f"[scenario] cycle={self.scenario_cycle} training_started "
                f"epochs={config['Epochs']}"
            )
        else:
            self._finish_scenario("Training failed to start: " + result.get("message", ""))

    def advance_auto_training_scenario(self, state: dict) -> None:
        if not self.scenario_active or state.get("busy"):
            if self.scenario_active:
                stage_label = {
                    "waiting_analysis": "analyzing all classes",
                    "waiting_apply": "applying approved predictions",
                    "waiting_training": "training",
                }.get(self.scenario_stage, self.scenario_stage)
                self.scenario_status.setText(
                    f"Cycle {self.scenario_cycle}/{self.scenario_max_cycles.value()} • "
                    f"{stage_label} • {state.get('progress') or 'working'} • "
                    f"{state.get('eta') or 'ETA calculating'}"
                )
            return
        if self.scenario_stage == "waiting_analysis":
            analysis = state.get("analysis") or {}
            if state.get("status") != "All-class analysis completed" or not analysis:
                self._finish_scenario(state.get("progress") or "All-class analysis failed.")
                return
            threshold = self.scenario_threshold.value() / 100.0
            preview = backend.preview_analysis_predictions(threshold)
            if not preview.get("ok"):
                self._finish_scenario(preview.get("message", "Preview failed."))
                return
            will_move = int(preview.get("will_move", 0))
            already_correct = int(preview.get("already_correct", 0))
            below = int(preview.get("below_threshold", 0))
            self._update_scenario_row(
                stage="Relabeling",
                moved=will_move,
                correct=already_correct,
                below=below,
                status="Applying",
            )
            if will_move < self.scenario_min_moved.value():
                self._finish_scenario(
                    f"Stopped: only {will_move} images qualified; minimum is "
                    f"{self.scenario_min_moved.value()}."
                )
                return
            result = backend.start_apply_analysis_predictions(threshold)
            if result.get("ok"):
                self.scenario_stage = "waiting_apply"
                backend.log_event(
                    f"[scenario] cycle={self.scenario_cycle} apply_started moved={will_move}"
                )
                self.scenario_status.setText(
                    f"Cycle {self.scenario_cycle}: applying {will_move} predictions..."
                )
            else:
                self._finish_scenario(result.get("message", "Relabeling failed."))
        elif self.scenario_stage == "waiting_apply":
            result = state.get("analysis_apply_result") or {}
            if result.get("status") != "completed" or not result.get("ok"):
                self._finish_scenario(result.get("message", "Relabeling failed."))
                return
            self.scenario_last_moved = int(result.get("moved", 0))
            self._update_scenario_row(moved=self.scenario_last_moved)
            self._start_scenario_training()
        elif self.scenario_stage == "waiting_training":
            if state.get("status") not in {"Training completed", "Training stopped safely"}:
                self._finish_scenario(state.get("progress") or "Training failed.")
                return
            with backend.STATE_LOCK:
                training_result = dict(backend.STATE.last_result or {})
                final_metrics = dict(backend.STATE.metrics or {})
            val_history = (training_result.get("history") or {}).get("val_accuracy") or []
            val_accuracy = max([float(value) for value in val_history], default=float(final_metrics.get("val_accuracy") or 0.0))
            self._update_scenario_row(
                stage="Completed", val=f"{val_accuracy:.2%}", status="Completed"
            )
            if val_accuracy > self.scenario_best_val + 0.001:
                self.scenario_best_val = val_accuracy
                self.scenario_stagnant_cycles = 0
            else:
                self.scenario_stagnant_cycles += 1
            if val_accuracy >= self.scenario_target_val.value() / 100.0:
                self._finish_scenario(f"Target reached: validation accuracy {val_accuracy:.2%}.")
            elif self.scenario_cycle >= self.scenario_max_cycles.value():
                self._finish_scenario("Maximum number of cycles reached.")
            elif self.scenario_stagnant_cycles >= self.scenario_patience.value():
                self._finish_scenario("Stopped because validation accuracy no longer improves.")
            else:
                self.scenario_cycle += 1
                self._add_scenario_row("Analyzing", "Running")
                self.scenario_stage = "waiting_analysis"
                self.scenario_status.setText(
                    f"Cycle {self.scenario_cycle}: analyzing all classes..."
                )
                result = backend.start_analysis_all_classes(self.scenario_config)
                if not result.get("ok"):
                    self._finish_scenario(result.get("message", "Analysis failed to start."))

    def _finish_scenario(self, message: str) -> None:
        self.scenario_active = False
        self.scenario_stage = "finished"
        self.scenario_status.setText(message)
        backend.log_event(
            f"[scenario] finished cycle={self.scenario_cycle} reason={message}"
        )
        self.scenario_stop_button.setEnabled(False)
        if hasattr(self, "scenario_current_row"):
            self._update_scenario_row(status=message)

    def open_analysis_folder(self) -> None:
        relative_folder = str(
            self.analysis_folder.currentData()
            or self.analysis_folder.currentText()
            or ""
        )
        if not relative_folder:
            QMessageBox.information(
                self, "Open folder", "Select an analysis folder first."
            )
            return
        result = backend.open_samples_folder(relative_folder)
        if not result.get("ok"):
            QMessageBox.warning(
                self,
                "Open folder",
                result.get("message", "Failed to open folder."),
            )

    def analysis_mode_changed(self) -> None:
        model_mode = self.analysis_source.currentData() == "model"
        self.analysis_action.setText("Run Analysis" if model_mode else "Load Images")
        self.analysis_result_signature = None
        if not model_mode:
            self.refresh_analysis_tree()

    def run_analysis(self) -> None:
        folder = self.analysis_folder.currentData() or self.analysis_folder.currentText()
        if self.analysis_source.currentData() == "folders":
            self.refresh_analysis_tree()
            self.show_images(str(folder))
            self.status.setPlainText(f"Loaded images from folder: {folder}")
            return
        self.analysis_result_signature = None
        result = backend.start_analysis({"folder": folder, "config": self.collect_settings()})
        if result.get("ok"):
            self.set_analyzed_class_name(str(folder))
        self.status.setPlainText(result.get("message", "Analysis requested"))

    def clean_analysis(self) -> None:
        backend.clear_analysis()
        self.mosaic.clear()
        self.selected_image = ""
        self.analysis_result_signature = None
        self.refresh_analysis_tree()

    def delete_image(self) -> None:
        if not self.selected_image:
            QMessageBox.information(self, "ML MicrOptik", "Select an image first.")
            return
        if QMessageBox.question(self, "Delete image", f"Delete {self.selected_image}?") != QMessageBox.StandardButton.Yes:
            return
        result = backend.delete_image(self.selected_image)
        if not result.get("ok"):
            QMessageBox.warning(self, "ML MicrOptik", result.get("message", "Delete failed"))
            return
        deleted_path = self.selected_image
        for row in range(self.mosaic.count() - 1, -1, -1):
            item = self.mosaic.item(row)
            if str(item.data(ROLE_PATH) or "") == deleted_path:
                self.mosaic.takeItem(row)
        self.selected_image = ""
        self.analysis_selection_changed()

    def delete_selected_images(self) -> None:
        selected_paths = [
            str(item.data(ROLE_PATH) or "")
            for item in self.mosaic.selectedItems()
            if item.data(ROLE_PATH)
        ]
        if not selected_paths:
            QMessageBox.information(
                self, "Delete images", "Select one or more images first."
            )
            return
        answer = QMessageBox.question(
            self,
            "Delete selected images",
            f"Delete {len(selected_paths)} selected image(s)?\n\nThis cannot be undone.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        result = backend.delete_images(selected_paths)
        if not result.get("ok"):
            QMessageBox.warning(
                self, "Delete images", result.get("message", "Delete failed.")
            )
        self.status.setPlainText(result.get("message", "Images deleted."))
        self.mosaic.clearSelection()
        self.selected_image = ""
        self.analysis_selection_changed()
        self.analysis_result_signature = None
        self.refresh_analysis_tree()
        self.status.setPlainText("Image deleted.")

    def refresh_charts(self) -> None:
        self.figure.clear()
        with backend.STATE_LOCK:
            result = backend.STATE.last_result or {}
            history = result.get("history") or {}
        series = [
            ("Loss", history.get("loss", []), history.get("val_loss", []), "loss", "val_loss"),
            ("Accuracy", history.get("accuracy", []), history.get("val_accuracy", []), "accuracy", "val_accuracy"),
        ]
        for index, (title, first, second, first_name, second_name) in enumerate(series, start=1):
            axis = self.figure.add_subplot(1, 3, index)
            axis.set_facecolor("#070a0e")
            axis.set_title(title, color="#e6edf3")
            if first:
                axis.plot(range(1, len(first) + 1), first, color="#4cc9f0", label=first_name)
            if second:
                axis.plot(range(1, len(second) + 1), second, color="#a78bfa", label=second_name)
            axis.tick_params(colors="#8b949e")
            if first or second:
                axis.legend()
        gap_axis = self.figure.add_subplot(1, 3, 3)
        gap_axis.set_facecolor("#070a0e")
        gap_axis.set_title("Generalization Gap", color="#e6edf3")
        accuracy = history.get("accuracy", [])
        val_accuracy = history.get("val_accuracy", [])
        gap = [a - b for a, b in zip(accuracy, val_accuracy)]
        if gap:
            gap_axis.plot(range(1, len(gap) + 1), gap, color="#22c55e", label="accuracy - val_accuracy")
            gap_axis.legend()
        gap_axis.tick_params(colors="#8b949e")
        self.canvas.draw_idle()

    def refresh_reports(self) -> None:
        while self.report_layout.count():
            item = self.report_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        report = backend.metric_reports()
        self.report_tooltip_widgets = []
        base = Path(backend.STATE.dataset_path) if backend.STATE.dataset_path else None
        viewport_height = self.report_scroll.viewport().height()
        image_view_height = max(320, min(760, viewport_height - 90))
        target_width = max(600, self.report_scroll.viewport().width() - 70)
        target_height = max(280, image_view_height - 48)
        class_count = self._report_class_count(base)
        loaded = 0
        total_height = 16
        if base:
            for file_info in report.get("files", []):
                path = base / file_info["name"]
                pixmap = QPixmap(str(path))
                if pixmap.isNull():
                    continue
                # Small/normal reports should remain compact and fit the
                # window. Large taxonomies keep their generated resolution so
                # their cells and labels remain readable and can be inspected
                # through the nested scroll bars.
                display_pixmap = pixmap
                is_wide_matrix = path.name in {
                    "confusion_matrix.png",
                    "confusion_matrix_percent.png",
                }
                if (
                    is_wide_matrix
                    and class_count <= 15
                    and pixmap.height() > target_height
                ):
                    # Keep both cell-dense confusion matrices wider so their
                    # values remain readable; only these reports may scroll.
                    display_pixmap = pixmap.scaled(
                        max(
                            target_width + 1,
                            int(pixmap.width() * target_height / pixmap.height()),
                        ),
                        target_height,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                elif class_count <= 15 and pixmap.width() > target_width:
                    display_pixmap = pixmap.scaled(
                        target_width,
                        target_height,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                elif class_count <= 15 and pixmap.height() > target_height:
                    display_pixmap = pixmap.scaled(
                        target_width,
                        target_height,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                card = QFrame()
                card.setObjectName("card")
                card_layout = QVBoxLayout(card)
                caption = QLabel(
                    file_info.get("display_name", file_info["name"])
                )
                caption.setStyleSheet("font-size: 14px; font-weight: 700; color: #e6edf3;")
                image = QLabel()
                image.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                image.setPixmap(display_pixmap)
                descriptions = file_info.get("descriptions") or {}
                tooltip = self._report_tooltip_html(
                    descriptions,
                    self.report_language,
                )
                for tooltip_widget in (card, caption, image):
                    tooltip_widget.setToolTip(tooltip)
                    tooltip_widget.setToolTipDuration(20000)
                    self.report_tooltip_widgets.append(
                        (tooltip_widget, descriptions)
                    )

                image_view = QScrollArea()
                image_view.setFrameShape(QFrame.Shape.NoFrame)
                image_view.setWidgetResizable(False)
                image_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image_view.setHorizontalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAsNeeded
                )
                image_view.setVerticalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAsNeeded
                )
                current_view_height = min(
                    image_view_height, display_pixmap.height() + 24
                )
                image_view.setFixedHeight(max(240, current_view_height))
                image_view.setWidget(image)

                card_height = max(240, current_view_height) + 62
                card.setMinimumHeight(card_height)
                card_layout.addWidget(caption)
                card_layout.addWidget(image_view)
                self.report_layout.addWidget(card)
                total_height += card_height + self.report_layout.spacing()
                loaded += 1
        if not loaded:
            empty = QLabel("Analysis reports not found.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setObjectName("muted")
            self.report_layout.addWidget(empty)
            total_height = 200
        self.report_layout.addStretch(1)
        self.report_container.setMinimumHeight(total_height)

    @staticmethod
    def _report_class_count(base: Path | None) -> int:
        if base is None:
            return 0
        report_path = base / "classification_report" / "classification_report.json"
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            report = payload.get("report") or {}
            names = [
                name
                for name, values in report.items()
                if isinstance(values, dict)
                and name not in {"macro avg", "weighted avg"}
            ]
            if names:
                return len(names)
        except (OSError, ValueError, TypeError):
            pass
        try:
            return len(backend.load_labels(base))
        except (OSError, ValueError, TypeError):
            return 0

    def on_tab_changed(self, index: int) -> None:
        name = self.tabs.tabText(index)
        if name == "Charts":
            self.refresh_charts()
        elif name == "Analysis Reports":
            self.refresh_reports()
        elif name == "Analysis":
            self.refresh_analysis_tree()
        elif name == "Sort by type":
            self.refresh_sort_results()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshot", action="store_true")
    args = parser.parse_args()
    if sys.platform == "win32":
        # Give Windows a stable identity for taskbar grouping. Without this,
        # a source/Python launch is grouped under the generic Python icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "MLMicrOptik.ModelBEANS"
        )
    application = QApplication(sys.argv)
    application.setApplicationName("ML MicrOptik")
    application.setWindowIcon(QIcon(str(ROOT / "AI.ico")))
    qdarktheme.setup_theme("dark", custom_colors={"primary": "#4cc9f0"})
    application.setStyleSheet(application.styleSheet() + APP_STYLE)
    window = TrainerWindow()
    window.show()
    if args.screenshot:
        def save_and_close():
            output = QT_DIR / "qt_preview.png"
            window.grab().save(str(output))
            print(output)
            window.close()
            application.quit()
        QTimer.singleShot(2500, save_and_close)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
