from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


FROZEN = bool(getattr(sys, "frozen", False))
QT_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
ROOT = QT_DIR if FROZEN else QT_DIR.parent
PROJECT_DIR = ROOT / "my_project"
for path in (ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.__stdout__ = sys.stdout
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
    sys.__stderr__ = sys.stderr

import app as backend

# PyInstaller imports the backend from its internal bundle. Keep user-changing
# settings and logs beside the installed EXE, where they remain writable and
# survive application upgrades.
if FROZEN:
    backend.BASE_DIR = PROJECT_DIR
    backend.PARENT_DIR = ROOT
    backend.APP_ROOT = ROOT
    backend.SETTINGS_PATH = PROJECT_DIR / "settings.json"
    backend.LOG_PATH = PROJECT_DIR / "app.log"
    backend.INDEX_PATH = PROJECT_DIR / "index.html"
    backend.HELP_PATH = PROJECT_DIR / "help.html"
import qdarktheme
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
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
    QStackedWidget,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextEdit,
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


FIELD_SPECS = [
    ("TrainingMode", "Training Mode", "combo", ["quick", "normal", "accurate", "user"]),
    ("Epochs", "Epochs", "text", None),
    ("BatchSize", "BatchSize", "text", None),
    ("ImgDim", "ImgDim", "text", None),
    ("ValidSplit", "ValidSplit", "text", None),
    ("Colour", "Colour", "combo", ["RGB", "GRAY"]),
    ("ChooseModeMl", "ChooseModeMl", "combo", ["FastCNN", "BalancedCNN", "ComplexCNN"]),
    ("Device", "Device", "text", None),
    ("LearningRate", "LearningRate", "text", None),
    ("WeightDecay", "WeightDecay", "text", None),
    ("DropoutRate1", "Dropout1", "text", None),
    ("DropoutRate2", "Dropout2", "text", None),
    ("DropoutRate3", "Dropout3", "text", None),
    ("L2Regularization", "L2", "text", None),
    ("MonitorMetric", "MonitorMetric", "combo", ["val_loss", "val_accuracy"]),
    ("EarlyStoppingPatience", "EarlyPatience", "text", None),
    ("ReduceLRPatience", "ReducePatience", "text", None),
    ("ReduceLRFactor", "ReduceFactor", "text", None),
    ("SaveBestOnly", "SaveBestOnly", "combo", ["True", "False"]),
    ("RestoreBestWeights", "RestoreBestWeights", "combo", ["True", "False"]),
    ("UseEfficientLoader", "UseEfficientLoader", "combo", ["True", "False"]),
    ("MaxBatchSize", "MaxBatchSize", "text", None),
    ("MaxImagesPerClass", "MaxImagesPerClass", "text", None),
    ("EfficientLoaderMinTotal", "EfficientMinTotal", "text", None),
    ("EfficientLoaderMinClass", "EfficientMinClass", "text", None),
    ("AutoBatchSizeThreshold", "AutoBatchThreshold", "text", None),
    ("UseMetricLearning", "UseMetricLearning", "combo", ["False", "True"]),
    ("MetricLearningType", "MetricType", "combo", ["triplet", "center", "combined"]),
    ("EmbeddingDim", "EmbeddingDim", "text", None),
    ("TripletMargin", "TripletMargin", "text", None),
    ("CenterLossAlpha", "CenterAlpha", "text", None),
    ("CenterLossFactor", "CenterFactor", "text", None),
]

INTEGER_FIELDS = {
    "Epochs", "BatchSize", "ImgDim", "EarlyStoppingPatience", "ReduceLRPatience",
    "MaxBatchSize", "MaxImagesPerClass", "EfficientLoaderMinTotal",
    "EfficientLoaderMinClass", "AutoBatchSizeThreshold", "EmbeddingDim",
}
ROLE_PATH = int(Qt.ItemDataRole.UserRole)
ROLE_KIND = ROLE_PATH + 1
MASTER_TRAINING_PASSWORD = "1304"
TRAINING_PASSWORD_HASH_KEY = "_TrainingAccessPasswordHash"

PRESETS = {
    "quick": {
        "LearningRate": "0.0012", "WeightDecay": "0.0001", "DropoutRate1": "0.10",
        "DropoutRate2": "0.20", "DropoutRate3": "0.25", "L2Regularization": "0.0001",
        "EarlyStoppingPatience": 5, "ReduceLRPatience": 2, "ReduceLRFactor": "0.35",
        "MaxBatchSize": 96, "EfficientLoaderMinTotal": 3000,
        "EfficientLoaderMinClass": 200, "AutoBatchSizeThreshold": 5000,
    },
    "normal": {
        "LearningRate": "0.0008", "WeightDecay": "0.001", "DropoutRate1": "0.20",
        "DropoutRate2": "0.30", "DropoutRate3": "0.35", "L2Regularization": "0.0005",
        "EarlyStoppingPatience": 8, "ReduceLRPatience": 4, "ReduceLRFactor": "0.5",
        "MaxBatchSize": 80, "EfficientLoaderMinTotal": 6000,
        "EfficientLoaderMinClass": 350, "AutoBatchSizeThreshold": 8000,
    },
    "accurate": {
        "LearningRate": "0.00035", "WeightDecay": "0.0003", "DropoutRate1": "0.15",
        "DropoutRate2": "0.25", "DropoutRate3": "0.30", "L2Regularization": "0.0005",
        "EarlyStoppingPatience": 12, "ReduceLRPatience": 6, "ReduceLRFactor": "0.4",
        "MaxBatchSize": 64, "EfficientLoaderMinTotal": 10000,
        "EfficientLoaderMinClass": 600, "AutoBatchSizeThreshold": 12000,
    },
}

# One shared field registry keeps the English and Ukrainian Training help in
# lockstep. Every FIELD_SPECS key must have one entry here.
TRAINING_FIELD_HELP = [
    (1, "TrainingMode", "quick / normal / accurate / user. A preset rewrites selected tuning fields; user preserves manual values.", "quick / normal / accurate / user. Пресет змінює частину параметрів; user зберігає ручні значення."),
    (1, "Epochs", "Maximum full dataset passes. More epochs do not guarantee better quality because EarlyStopping may stop earlier. Test: 5–20; normal: 50–150 while validation improves.", "Максимальна кількість повних проходів по датасету. Більше епох не гарантує кращу якість, бо EarlyStopping може завершити раніше. Тест: 5–20; робоче навчання: 50–150, поки validation покращується."),
    (1, "BatchSize", "Images per optimizer step. 8–32 is a safe start; larger values need more VRAM and may change generalization.", "Кількість зображень на один крок оптимізатора. Безпечний старт 8–32; більше значення потребує більше VRAM і може змінити узагальнення."),
    (1, "ImgDim", "Square input size. 64–128 is typical. Larger values keep detail but increase time/VRAM. Changing it makes an existing model structurally incompatible.", "Квадратний розмір входу. Типово 64–128. Більше зберігає деталі, але збільшує час і VRAM. Зміна робить стару модель структурно несумісною."),
    (1, "ValidSplit", "Validation fraction from 0 to 1; normally 0.1–0.2. Too small is noisy; too large removes training data. Similar packets from one source can still inflate validation.", "Частка validation від 0 до 1; зазвичай 0.1–0.2. Замала дає шумну оцінку, завелика забирає train-дані. Схожі пакети одного зразка все одно можуть завищити validation."),
    (1, "Colour", "RGB or GRAY. RGB keeps color; GRAY uses one channel. Changing it changes the model input structure.", "RGB або GRAY. RGB зберігає колір, GRAY використовує один канал. Зміна міняє структуру входу моделі."),
    (1, "ChooseModeMl", "FastCNN / BalancedCNN / ComplexCNN. Controls architecture capacity and compatibility. Start with BalancedCNN.", "FastCNN / BalancedCNN / ComplexCNN. Визначає складність і сумісність архітектури. Починайте з BalancedCNN."),
    (1, "Device", "Export/backend target identifier. Keep C2S10 unless the deployment pipeline explicitly requires another target.", "Ідентифікатор цілі backend/export. Залишайте C2S10, якщо система розгортання явно не потребує іншої цілі."),
    (2, "LearningRate", "Optimizer step size. Start near 0.0005; 0.001 learns faster but may oscillate; 0.0001 is safer for fine-tuning. Too low can look like no learning.", "Крок оптимізатора. Старт близько 0.0005; 0.001 швидше, але може коливатись; 0.0001 безпечніше для донавчання. Замале значення виглядає як відсутність навчання."),
    (2, "WeightDecay", "Optimizer weight penalty, typically 0.0001–0.001. It reduces memorization; excessive values suppress useful weights and cause underfitting.", "Штраф ваг оптимізатора, типово 0.0001–0.001. Зменшує запам'ятовування; завелике значення пригнічує корисні ваги й викликає недонавчання."),
    (2, "DropoutRate1", "Drop fraction in the first configured block, range 0–1. Start 0.1–0.3. Higher values weaken early feature learning.", "Частка вимкнення у першому блоці, діапазон 0–1. Старт 0.1–0.3. Більше значення послаблює навчання базових ознак."),
    (2, "DropoutRate2", "Drop fraction in the middle configured block, range 0–1. Start 0.2–0.4.", "Частка вимкнення у середньому блоці, діапазон 0–1. Старт 0.2–0.4."),
    (2, "DropoutRate3", "Drop fraction in the last configured block, range 0–1. Start 0.3–0.5. Excessive dropout can prevent convergence.", "Частка вимкнення в останньому блоці, діапазон 0–1. Старт 0.3–0.5. Завеликий dropout може не дати моделі зійтися."),
    (2, "L2Regularization", "Squared-weight penalty, typically 0.0001–0.001. It combines with WeightDecay, so high values in both can over-regularize the model.", "Квадратичний штраф ваг, типово 0.0001–0.001. Працює разом із WeightDecay, тому великі значення обох можуть надмірно послабити модель."),
    (3, "MonitorMetric", "val_loss or val_accuracy. This single metric controls checkpoint selection, learning-rate reduction and EarlyStopping. val_loss is normally more sensitive.", "val_loss або val_accuracy. Саме ця метрика керує checkpoint, зменшенням learning rate та EarlyStopping. val_loss зазвичай чутливіша."),
    (3, "EarlyStoppingPatience", "EPOCHS WITHOUT MonitorMetric IMPROVEMENT BEFORE TRAINING STOPS. 0–2 can terminate on ordinary noise; start with 8–15, or 20+ for slow metric learning.", "КІЛЬКІСТЬ ЕПОХ БЕЗ ПОКРАЩЕННЯ MonitorMetric ДО ДОСТРОКОВОЇ ЗУПИНКИ. Значення 0–2 може зупинити навчання через звичайний шум; починайте з 8–15, для повільного metric learning — 20+."),
    (3, "ReduceLRPatience", "Epochs without improvement before reducing LearningRate. Normally 3–6 and lower than EarlyStoppingPatience so the model gets time at the reduced rate.", "Епохи без покращення до зменшення LearningRate. Зазвичай 3–6 і менше за EarlyStoppingPatience, щоб модель встигла попрацювати зі зниженим LR."),
    (3, "ReduceLRFactor", "Multiplier applied to LearningRate after a plateau; must be between 0 and 1. 0.5 halves LR; 0.2 is aggressive.", "Множник LearningRate після плато; має бути між 0 та 1. 0.5 ділить LR навпіл; 0.2 — агресивне зменшення."),
    (3, "SaveBestOnly", "True / False. True keeps only the best checkpoint according to MonitorMetric and prevents a worse later epoch replacing it.", "True / False. True зберігає тільки найкращий checkpoint за MonitorMetric і не дає гіршій пізній епосі його замінити."),
    (3, "RestoreBestWeights", "True / False. True restores the best monitored epoch after training or EarlyStopping instead of retaining the last epoch.", "True / False. True після завершення або EarlyStopping повертає ваги найкращої контрольованої епохи, а не останньої."),
    (4, "UseEfficientLoader", "True / False. Enables the large-dataset loading path when configured thresholds are exceeded.", "True / False. Дозволяє режим завантаження великих датасетів після перевищення налаштованих порогів."),
    (4, "MaxBatchSize", "Upper limit for automatic batch growth. Typical 32–64; lower it after VRAM errors.", "Верхня межа автоматичного збільшення batch. Типово 32–64; зменшуйте після помилок VRAM."),
    (4, "MaxImagesPerClass", "Maximum loaded images per class. 0 means unlimited. A nonzero value changes the real training data and may hide class imbalance.", "Максимум завантажених зображень одного класу. 0 — без обмеження. Ненульове значення змінює реальні train-дані й може приховати дисбаланс."),
    (4, "EfficientLoaderMinTotal", "Total-image threshold that allows the efficient loader. Keep below the expected dataset size if you want it to activate.", "Поріг загальної кількості зображень для efficient loader. Він має бути нижчим за розмір датасету, якщо режим повинен активуватись."),
    (4, "EfficientLoaderMinClass", "Largest-class image threshold that can activate the efficient loader.", "Поріг кількості зображень у найбільшому класі, який може активувати efficient loader."),
    (4, "AutoBatchSizeThreshold", "Total-image threshold for automatic BatchSize increase, capped by MaxBatchSize.", "Поріг загальної кількості зображень для автоматичного збільшення BatchSize, обмеженого MaxBatchSize."),
    (5, "UseMetricLearning", "False / True. Enables embedding-oriented behavior. Turn it on only when distances and cluster separation are required.", "False / True. Вмикає навчання embedding. Використовуйте лише коли потрібні відстані та розділення кластерів."),
    (5, "MetricLearningType", "triplet / center / combined. Selects the embedding objective. combined uses both mechanisms and is harder to tune.", "triplet / center / combined. Вибирає ціль embedding. combined поєднує обидва механізми й складніше налаштовується."),
    (5, "EmbeddingDim", "Embedding vector length. Start with 64 or 128; 256 costs more memory and can be harder to separate.", "Довжина embedding-вектора. Починайте з 64 або 128; 256 потребує більше пам'яті й може гірше розділятися."),
    (5, "TripletMargin", "Required positive-negative distance gap. Start 0.5; practical range 0.2–1.0. Too high can leave many unsatisfied triplets.", "Потрібний розрив між positive і negative. Старт 0.5; практичний діапазон 0.2–1.0. Завелике значення залишає багато невиконаних triplet-умов."),
    (5, "CenterLossAlpha", "Class-center update rate, range 0–1. Start 0.5. High values move centers abruptly and can destabilize embeddings.", "Швидкість оновлення центрів класів, діапазон 0–1. Старт 0.5. Велике значення різко рухає центри й може дестабілізувати embedding."),
    (5, "CenterLossFactor", "Center-loss contribution to total loss. Start near 0.003. Too high may collapse features around centers and hurt classification.", "Внесок center loss у загальну функцію втрат. Старт близько 0.003. Завелике значення може стягнути ознаки до центрів і погіршити класифікацію."),
]


def training_help_html(language: str) -> str:
    ukrainian = language == "Українська"
    titles = {
        1: "Пріоритет 1 — дані та сумісність" if ukrainian else "Priority 1 — data and compatibility",
        2: "Пріоритет 2 — оптимізація та регуляризація" if ukrainian else "Priority 2 — optimization and regularization",
        3: "Пріоритет 3 — контроль і завершення" if ukrainian else "Priority 3 — control and termination",
        4: "Пріоритет 4 — завантаження та пам'ять" if ukrainian else "Priority 4 — loading and memory",
        5: "Пріоритет 5 — metric learning" if ukrainian else "Priority 5 — metric learning",
    }
    intro = (
        "Усі 32 поля вкладки Training. Значення в інтерфейсі та settings.json мають однакові назви."
        if ukrainian else
        "All 32 fields from the Training tab. UI and settings.json use the same keys."
    )
    warning = (
        "УВАГА: EarlyStoppingPatience може завершити навчання раніше за Epochs. "
        "MonitorMetric визначає, що вважається покращенням. ReduceLRPatience має бути меншим, "
        "щоб модель встигла навчатись зі зниженим LearningRate."
        if ukrainian else
        "WARNING: EarlyStoppingPatience can end training before Epochs. MonitorMetric defines improvement. "
        "ReduceLRPatience should be lower so the model can train at the reduced LearningRate."
    )
    parts = [
        "<html><body style='font-family:Segoe UI;color:#e6edf3;background:#070a0e'>",
        f"<p>{intro}</p>",
        f"<div style='border:2px solid #ff4d4f;background:#351316;color:#ff8a80;padding:12px;font-weight:800'>{warning}</div>",
    ]
    current = None
    for priority, key, english, ukrainian_text in TRAINING_FIELD_HELP:
        if priority != current:
            current = priority
            parts.append(f"<h2 style='color:#4cc9f0;margin-top:22px'>{titles[priority]}</h2>")
        text = ukrainian_text if ukrainian else english
        danger = key == "EarlyStoppingPatience"
        style = "border:2px solid #ff4d4f;background:#351316;color:#ff8a80" if danger else "border:1px solid #30363d;background:#161b22"
        parts.append(f"<div style='{style};padding:10px;margin:7px 0'><b>{key}</b><br>{text}</div>")
    parts.append("</body></html>")
    return "".join(parts)

HELP_SECTIONS = {
    "English": [
        ("All Training Fields", "__TRAINING_FIELDS__"),
        ("Quick Start", """QUICK START

1. Click “Select Model Folder” and choose the model root directory.
2. Verify that the root contains a SAMPLES folder with one subfolder per class.
3. Select a Training Mode or enter Custom values.
4. Click “Save”. This writes all values to my_project/settings.json.
5. Set Epochs. The Training tab is last; its advanced fields require a password.
6. Click “Start Trainer” below the progress bar in the left panel.
7. Watch status, ETA, epoch, progress, loss and accuracy in the left panel.
8. Use the first tab, Analysis, to load source images or run model prediction.
9. Open Charts for training curves and Analysis Reports for generated PNG files.
10. Use Console when an operation fails or appears to stop.

Recommended first run:
• Training Mode: normal
• Epochs: 5
• BatchSize: 16 or 32
• ImgDim: 100
• ValidSplit: 0.1
• LearningRate: 0.0005

"""),
        ("Model Folder", """MODEL FOLDER AND FILE STRUCTURE

“Select Model Folder” selects the project/model root, not an individual class.
“Save” stores the selected path and every training value in settings.json.

Expected structure:
ModelRoot/
  SAMPLES/
    ClassA/
      image_001.png
    ClassB/
      image_002.png
  model.keras
  best_model.keras
  Settings.txt
  feature_analysis/
  metric_learning_analysis/

SAMPLES is required for training and folder-based analysis.
Each direct subfolder of SAMPLES is treated as one class. Folder names become
class labels, so use stable, unique names.

model.keras is the main saved model. If it exists and its input size, color mode,
class count and architecture match, training may continue from it.

best_model.keras is the best checkpoint selected by the monitored validation
metric. Settings.txt contains a human-readable training summary.

feature_analysis and metric_learning_analysis contain PNG reports displayed in
Analysis Reports.

Common mistakes:
• selecting SAMPLES instead of ModelRoot;
• placing images directly in SAMPLES without class subfolders;
• changing ImgDim, Colour or class count while reusing an incompatible model;
• renaming class folders after a model was trained."""),
        ("Training", """TRAINING WORKFLOW

Training Mode:
• quick — fast experiments, lighter regularization, higher learning rate;
• normal — balanced default for most datasets;
• accurate — slower tuning with more patience;
• user — preserves and uses every manually entered value.

The Training tab is the last tab. While it is locked, only Epochs remains
editable. Enter the administrator or saved custom password and press “Unlock”
to edit the advanced fields or use “Release Model”. “Lock” protects them again.
After unlocking, press “Change Password”, enter the new password twice and
press “Save”. The custom password is stored as a hash, not readable text.

“Start Trainer” is on the left, directly below the progress bar. It first saves
the current values, then starts training in a background Python thread. The
interface remains responsive and the operator can change Epochs without
unlocking the advanced fields.

Left panel indicators:
• Status — current backend state or final error.
• Progress bar / Progress % — completed portion of the current operation.
• ETA — estimated remaining time based on recent epochs.
• Epoch — current epoch and total epochs.
• Loss — training objective; normally trends downward.
• Train Class Acc — classification accuracy on training samples.
• Val Loss — loss on held-out validation samples.
• Val Class Acc — validation classification accuracy.
• Quality — summary derived from available model/analysis reports.

“Release Model” clears TensorFlow/Keras model resources and runs garbage
collection. Use it after a failed load or when GPU memory remains occupied.

Do not close the program during training. If progress stops, inspect Console.
A lower training loss alone does not prove good generalization; compare
validation metrics and Generalization Gap."""),
        ("Analysis", """ANALYSIS TAB

Image Source:
• Load from Folders — reads images directly from the selected SAMPLES category.
  No model is loaded and no prediction is performed.
• Run Model Analysis — loads model.keras, preprocesses every image in the chosen
  category and groups results by predicted class.

The main button changes automatically:
• “Load Images” in folder mode;
• “Run Analysis” in model mode.

Category selector chooses which SAMPLES subfolder is used.
The left tree shows source folders in folder mode and predicted classes after a
completed model analysis. The number column shows image count.

Click a folder/class to display its mosaic. In model mode each caption also
shows prediction confidence.

Buttons:
• Clean — clears current analysis results and restores the source folder tree.
• Delete Image — permanently deletes the selected source image from disk.
• Refresh — rescans SAMPLES and rebuilds the folder tree.

Delete Image cannot be undone. Select the image carefully.

If Run Analysis fails, verify model.keras, Labels.txt/class order, ImgDim, Colour
and the number of model output classes. Read Console for the exact traceback."""),
        ("Charts & Reports", """CHARTS

“Refresh Charts” redraws history from the latest training result.

Loss:
• loss — training loss;
• val_loss — validation loss.
If loss falls while val_loss rises, the model is probably overfitting.

Accuracy:
• accuracy — training classification accuracy;
• val_accuracy — validation classification accuracy.
A large persistent difference suggests weak generalization.

Generalization Gap = accuracy - val_accuracy.
One line is correct because this chart already represents a difference.
Near zero is usually desirable. A growing positive gap can indicate overfitting.

ANALYSIS REPORTS

“Refresh Reports” rescans feature_analysis and metric_learning_analysis.
Each PNG uses the available width while preserving its original aspect ratio.
Reports are arranged one per row with vertical scrolling.

Typical files:
• class_counts — number of images in every class;
• class_intra_distance — compactness inside each class;
• inter_class_distance — separation between classes;
• class_similarity_heatmap / similarity_heatmap — pairwise similarity;
• embedding_distribution — visual distribution of feature embeddings.

Good classification accuracy can coexist with a poor embedding distribution.
Use both training charts and analysis reports before accepting a model."""),
        ("Console", """CONSOLE AND DIAGNOSTICS

Console displays the current Python log from my_project/app.log.
The log is reset every time the application starts.

Use Console to verify:
• settings were loaded;
• training or analysis entered the worker thread;
• data preparation is progressing;
• epochs and batches are advancing;
• model files were saved;
• the exact exception and traceback after a failure.

Common symptoms:
• “SAMPLES folder not found” — wrong Model Folder was selected.
• “model.keras not found” — model analysis cannot run before a model exists.
• shape mismatch — ImgDim, Colour, classes or architecture differ from the model.
• out of memory — reduce BatchSize, MaxBatchSize or ImgDim.
• validation becomes worse — lower LearningRate or strengthen regularization.

The interface status is a short summary; Console is the authoritative detailed
diagnostic view."""),
        ("Buttons", """BUTTON REFERENCE

GLOBAL
• Help — opens this bilingual guide.
• Select Model Folder — selects the model/dataset root directory.
• Save — writes the folder and every field to my_project/settings.json.

TRAINING
• Start Trainer — below the progress bar; saves settings and launches training.
• Unlock — unlocks advanced Training fields with an authorized password.
• Lock — protects all Training fields except Epochs again.
• Change Password — after unlocking, requests the new password twice and saves it.
• Release Model — clears loaded Keras/TensorFlow resources.

ANALYSIS
• Load Images — displays images from the selected SAMPLES folder.
• Run Analysis — predicts the selected folder with model.keras.
• Clean — removes current in-memory analysis results.
• Delete Image — permanently deletes the selected image file.
• Refresh — rescans class folders and image counts.

CHARTS
• Refresh Charts — redraws Loss, Accuracy and Generalization Gap.

ANALYSIS REPORTS
• Refresh Reports — rescans report folders and reloads PNG files.

HELP
• English / Українська — changes help language.
• Section tabs — jump directly to a topic.
• Close — closes Help without changing program settings."""),
        ("Base Settings", """BASE SETTINGS REFERENCE

TrainingMode — selects quick, normal, accurate or user behavior. Selecting a
preset updates several advanced fields. Use user for fully manual control.

Epochs — full passes through the training dataset.
Start: 5–20. Too low underfits; too high wastes time or overfits.

BatchSize — images processed in one optimization step.
Start: 16 or 32. Reduce to 8 on low VRAM. Large values can be faster but require
more memory and may generalize differently.

ImgDim — square input image size in pixels.
Typical: 64–128. Larger values preserve detail but increase memory and time.
Changing ImgDim can make an existing model incompatible.

ValidSplit — fraction reserved for validation.
Typical: 0.1 or 0.2. Too small gives noisy validation; too large reduces training
data, especially for small datasets.

Colour — RGB or GRAY input.
Use RGB when color matters. Use GRAY only when color is irrelevant.
Changing Colour changes model input channels.

ChooseModeMl:
• FastCNN — light and fast;
• BalancedCNN — default balance;
• ComplexCNN — deeper and slower, useful for difficult data.
Architecture must match an existing model.

Device — backend/device identifier used by the project. Keep C2S10 unless the
processing pipeline explicitly requires another value.

LearningRate — optimizer step size.
Start near 0.0005. Too high causes unstable loss; too low learns very slowly.

WeightDecay — optimizer weight penalty.
Typical: 0.0001–0.01. Helps overfitting; excessive values suppress learning.

DropoutRate1/2/3 — fraction of activations dropped during training.
Typical progression: 0.2 / 0.3 / 0.4. Too much dropout causes underfitting.

L2Regularization — squared-weight penalty.
Typical: 0.0001–0.01. Increase carefully when train quality greatly exceeds
validation quality."""),
        ("Advanced Settings", """ADVANCED SETTINGS REFERENCE

MonitorMetric — metric used by EarlyStopping and ReduceLROnPlateau.
val_loss is usually the most stable; val_accuracy prioritizes classification.

EarlyStoppingPatience — epochs without improvement before stopping.
Typical: 5–12. Too low may stop normal fluctuations; too high wastes time.

ReduceLRPatience — epochs without improvement before reducing LearningRate.
Typical: 2–6. It should normally be lower than EarlyStoppingPatience.

ReduceLRFactor — multiplier applied to LearningRate.
Typical: 0.3–0.5. Example: 0.5 halves the learning rate.

SaveBestOnly — saves only the best monitored checkpoint. Recommended: True.
RestoreBestWeights — restores the best weights after training. Recommended: True.

UseEfficientLoader — optimized loading for large datasets.
Recommended: True for large datasets; either mode is acceptable for small tests.

MaxBatchSize — upper limit for automatic batch growth.
Reduce it when GPU memory is unstable.

MaxImagesPerClass — optional per-class limit. 0 means unlimited.
Use 100–500 only for quick experiments or controlled balancing.

EfficientLoaderMinTotal — total-image threshold for efficient loading.
EfficientLoaderMinClass — per-class threshold for efficient loading.
AutoBatchSizeThreshold — dataset size at which automatic batch logic activates.

UseMetricLearning — enables embedding-oriented metric learning.
Keep False unless distances between embeddings are an explicit requirement.

MetricLearningType — metric objective, such as triplet, center or combined.
EmbeddingDim — embedding vector length. Typical: 64–256; start at 128.
TripletMargin — required positive/negative distance gap. Typical: 0.2–1.0.
CenterLossAlpha — update strength for class centers.
CenterLossFactor — contribution of center loss to total loss.

Metric-learning values interact strongly. Change one group at a time and inspect
embedding_distribution, intra-class distance and inter-class distance reports."""),
        ("Developer", """DEVELOPER

Developer company: MicrOptik
Developer: Cherekh Yurii
Email: uzfm@ukr.net
Phone: +380931041315
Messengers: Viber, Telegram, WhatsApp, Signal"""),
    ],
    "Українська": [
        ("Усі поля Training", "__TRAINING_FIELDS__"),
        ("Швидкий старт", """ШВИДКИЙ СТАРТ

1. Натисни «Select Model Folder» і вибери кореневу папку моделі.
2. Перевір, що в ній є SAMPLES з окремою підпапкою для кожного класу.
3. Вибери Training Mode або введи власні значення.
4. Натисни «Save» — усі параметри запишуться в my_project/settings.json.
5. Задай Epochs. Training є останньою вкладкою, а її розширені поля захищені паролем.
6. Натисни «Start Trainer» зліва під смугою прогресу.
7. Стеж за статусом, ETA, епохою, прогресом, loss і accuracy зліва.
8. Перша вкладка Analysis завантажує вихідні зображення або запускає модель.
9. Charts показує історію навчання, Analysis Reports — готові PNG-звіти.
10. Якщо операція зупинилась або впала, відкрий Console.

Рекомендований перший запуск:
• Training Mode: normal
• Epochs: 5
• BatchSize: 16 або 32
• ImgDim: 100
• ValidSplit: 0.1
• LearningRate: 0.0005

"""),
        ("Папка моделі", """ПАПКА МОДЕЛІ ТА СТРУКТУРА ФАЙЛІВ

«Select Model Folder» вибирає корінь проєкту/моделі, а не окремий клас.
«Save» зберігає шлях і всі значення в settings.json.

Очікувана структура:
ModelRoot/
  SAMPLES/
    ClassA/
      image_001.png
    ClassB/
      image_002.png
  model.keras
  best_model.keras
  Settings.txt
  feature_analysis/
  metric_learning_analysis/

SAMPLES обов’язкова для навчання й аналізу з папок. Кожна безпосередня
підпапка SAMPLES є окремим класом, а її назва стає міткою класу.

model.keras — основна збережена модель. Продовження навчання можливе лише коли
розмір входу, колір, кількість класів і архітектура сумісні.

best_model.keras — найкращий checkpoint за контрольованою validation-метрикою.
Settings.txt — текстовий звіт. Папки feature_analysis і
metric_learning_analysis містять PNG для Analysis Reports.

Типові помилки: вибрати SAMPLES замість ModelRoot; покласти файли без папок
класів; змінити ImgDim/Colour/класи для старої моделі; перейменувати класи після
навчання."""),
        ("Навчання", """ПРОЦЕС НАВЧАННЯ

Training Mode:
• quick — швидкий експеримент;
• normal — збалансований режим за замовчуванням;
• accurate — повільніше, але з більшою терплячістю;
• user — використовує всі ручні значення без автозаміни.

Training є останньою вкладкою. Поки вона заблокована, можна змінювати тільки
Epochs. Введи пароль адміністратора або власний збережений пароль і натисни
«Unlock», щоб редагувати розширені параметри та користуватися «Release Model».
«Lock» знову блокує всі поля, крім Epochs. Після розблокування натисни
«Change Password», двічі введи новий пароль і натисни «Save». Власний пароль
зберігається як хеш, а не відкритий текст.

«Start Trainer» розташована зліва безпосередньо під смугою прогресу. Кнопка
спочатку зберігає параметри, потім запускає навчання у фоновому Python-потоці.
Оператор може змінити Epochs і запустити навчання без розблокування розширених
полів. Інтерфейс залишається активним.

Показники зліва:
• Status — поточний стан або коротка помилка;
• Progress / Progress % — виконана частина;
• ETA — оцінка часу до завершення;
• Epoch — поточна/загальна епоха;
• Loss — функція втрат на train;
• Train Class Acc — точність на train;
• Val Loss і Val Class Acc — показники на validation;
• Quality — підсумок доступних звітів якості.

«Release Model» очищає ресурси TensorFlow/Keras і пам’ять. Використовуй після
невдалого завантаження або якщо GPU-пам’ять не звільнилась.

Не закривай програму під час навчання. Низький train loss сам по собі не означає
хорошу модель — порівнюй validation і Generalization Gap."""),
        ("Аналіз", """ВКЛАДКА ANALYSIS

Image Source:
• Load from Folders — просто читає зображення з вибраної категорії SAMPLES;
• Run Model Analysis — завантажує model.keras, обробляє всі зображення категорії
  й групує їх за передбаченим класом.

Основна кнопка автоматично змінюється:
• «Load Images» для папок;
• «Run Analysis» для моделі.

Список категорій вибирає підпапку SAMPLES. Ліве дерево показує папки у звичайному
режимі та передбачені класи після модельного аналізу. Колонка Images — кількість.

Клік по папці/класу відкриває мозаїку. Після аналізу біля назви картинки
показується впевненість прогнозу.

Кнопки:
• Clean — очищає результат аналізу й повертає дерево папок;
• Delete Image — назавжди видаляє вибраний вихідний файл;
• Refresh — повторно сканує SAMPLES.

Delete Image не можна скасувати. Якщо аналіз падає, перевір model.keras,
Labels.txt/порядок класів, ImgDim, Colour і кількість виходів моделі."""),
        ("Графіки і звіти", """CHARTS

«Refresh Charts» перемальовує історію останнього навчання.

Loss показує loss і val_loss. Якщо loss падає, а val_loss росте — ймовірне
перенавчання.

Accuracy показує accuracy і val_accuracy. Великий стабільний розрив означає
слабку узагальнювальну здатність.

Generalization Gap = accuracy - val_accuracy.
Одна лінія правильна, бо це вже різниця двох метрик. Значення близьке до нуля
зазвичай краще; ріст додатного gap може означати перенавчання.

ANALYSIS REPORTS

«Refresh Reports» повторно сканує feature_analysis і metric_learning_analysis.
Кожен PNG займає доступну ширину, але зберігає власні пропорції. Один звіт
розташовується в одному рядку; навігація — вертикальною прокруткою.

class_counts — кількість зображень; class_intra_distance — компактність класів;
inter_class_distance — відстані між класами; heatmap — попарна схожість;
embedding_distribution — розподіл ознак. Висока accuracy не гарантує хорошого
embedding, тому перевіряй і графіки навчання, і звіти."""),
        ("Консоль", """КОНСОЛЬ І ДІАГНОСТИКА

Console показує поточний Python-лог із my_project/app.log. Файл очищається при
кожному запуску програми.

У консолі перевіряй: завантаження settings; запуск worker; підготовку даних;
batch/epoch прогрес; збереження моделі; точний exception і traceback.

Типові проблеми:
• SAMPLES folder not found — вибрано неправильний корінь;
• model.keras not found — ще немає моделі для аналізу;
• shape mismatch — не збігаються ImgDim, Colour, класи або архітектура;
• out of memory — зменш BatchSize, MaxBatchSize або ImgDim;
• validation погіршується — зменш LearningRate або відрегулюй regularization.

Статус зліва — короткий підсумок. Console — головне джерело детальної причини."""),
        ("Кнопки", """ДОВІДНИК КНОПОК

ЗАГАЛЬНІ
• Help — відкриває цей двомовний довідник.
• Select Model Folder — вибирає корінь моделі/датасету.
• Save — записує шлях і всі поля в my_project/settings.json.

TRAINING
• Start Trainer — під смугою прогресу; зберігає параметри й запускає навчання.
• Unlock — відкриває розширені поля через авторизований пароль.
• Lock — знову блокує всі поля Training, крім Epochs.
• Change Password — після розблокування просить двічі ввести й зберігає новий пароль.
• Release Model — звільняє ресурси Keras/TensorFlow.

ANALYSIS
• Load Images — показує файли вибраної папки SAMPLES.
• Run Analysis — робить прогноз model.keras.
• Clean — очищає результат у пам’яті.
• Delete Image — назавжди видаляє вибране зображення.
• Refresh — повторно сканує класи та кількість файлів.

CHARTS
• Refresh Charts — оновлює Loss, Accuracy і Generalization Gap.

ANALYSIS REPORTS
• Refresh Reports — повторно завантажує PNG-звіти.

HELP
• English / Українська — перемикає мову.
• Тематичні вкладки — швидкий перехід до розділу.
• Close — закриває довідник без зміни налаштувань."""),
        ("Базові параметри", """БАЗОВІ ПАРАМЕТРИ

TrainingMode — quick, normal, accurate або user. Preset змінює частину
розширених полів; user залишає ручні значення.

Epochs — повні проходи по датасету. Почни з 5–20. Замало — недонавчання,
забагато — зайвий час або перенавчання.

BatchSize — зображення на один крок. Почни з 16/32, для малої VRAM — 8.

ImgDim — квадратний розмір входу. Типово 64–128. Більше — більше деталей,
пам’яті та часу. Зміна може зробити стару модель несумісною.

ValidSplit — частка validation, зазвичай 0.1 або 0.2.

Colour — RGB або GRAY. RGB, якщо колір важливий; GRAY — якщо ні.

ChooseModeMl: FastCNN — швидкий; BalancedCNN — основний; ComplexCNN — глибший.

Device — ідентифікатор режиму backend. Залиш C2S10 без спеціальної причини.

LearningRate — крок оптимізатора. Старт 0.0005. Завеликий робить loss
нестабільним, замалий дуже сповільнює навчання.

WeightDecay — штраф ваг, типово 0.0001–0.01.
DropoutRate1/2/3 — частка вимкнених активацій; орієнтир 0.2/0.3/0.4.
L2Regularization — L2-штраф, типово 0.0001–0.01.
Надмірна regularization призводить до недонавчання."""),
        ("Розширені параметри", """РОЗШИРЕНІ ПАРАМЕТРИ

MonitorMetric — метрика для EarlyStopping і ReduceLROnPlateau. val_loss
зазвичай стабільніша; val_accuracy орієнтується на точність.

EarlyStoppingPatience — епохи без покращення до зупинки, типово 5–12.
ReduceLRPatience — епохи до зменшення LearningRate, типово 2–6.
ReduceLRFactor — множник, типово 0.3–0.5; 0.5 ділить LR навпіл.

SaveBestOnly — зберігати лише найкращий checkpoint. Рекомендовано True.
RestoreBestWeights — повернути найкращі ваги. Рекомендовано True.

UseEfficientLoader — оптимізоване завантаження великих датасетів.
MaxBatchSize — верхня межа автоматичного batch.
MaxImagesPerClass — ліміт на клас; 0 означає без обмеження.
EfficientLoaderMinTotal — поріг загальної кількості зображень.
EfficientLoaderMinClass — поріг кількості на клас.
AutoBatchSizeThreshold — поріг автоматичної логіки batch.

UseMetricLearning — вмикає навчання embedding-відстаней. Залиш False, якщо
відстані ознак не є окремою вимогою.

MetricLearningType — triplet, center або combined.
EmbeddingDim — довжина embedding, типово 64–256, старт 128.
TripletMargin — потрібний розрив відстаней, типово 0.2–1.0.
CenterLossAlpha — швидкість оновлення центрів класів.
CenterLossFactor — внесок center loss у загальну функцію втрат.

Змінюй metric-learning параметри по одній групі й перевіряй
embedding_distribution, intra-class та inter-class distance."""),
        ("Розробник", """РОЗРОБНИК

Компанія розробника: MicrOptik
Розробник: Cherekh Yurii
Email: uzfm@ukr.net
Телефон: +380931041315
Месенджери: Viber, Telegram, WhatsApp, Signal"""),
    ],
}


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
        self.last_log = ""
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
        layout.addWidget(QLabel("Dataset folder"))
        self.dataset = QLineEdit()
        self.dataset.setPlaceholderText(r"Example: D:\Models\MyModel")
        layout.addWidget(self.dataset)
        row = QHBoxLayout()
        row.addWidget(button("Select Model Folder", self.browse_dataset))
        row.addWidget(button("Save", self.save_settings))
        layout.addLayout(row)
        self.status_pill = QLabel("Ready")
        self.status_pill.setStyleSheet("color:#4cc9f0; font-weight:700; padding:5px;")
        layout.addWidget(self.status_pill)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        start_row = QHBoxLayout()
        self.start_training_button = button("Start Trainer", self.start_training, True)
        start_row.addWidget(self.start_training_button)
        start_row.addStretch(1)
        layout.addLayout(start_row)
        self.status = QTextEdit()
        self.status.setReadOnly(True)
        self.status.setMaximumHeight(90)
        layout.addWidget(self.status)
        metrics = QGridLayout()
        for index, (key, caption) in enumerate([
            ("eta", "ETA"), ("epoch", "Epoch"), ("percent", "Progress %"),
            ("loss", "Loss"), ("accuracy", "Train Class Acc"),
            ("val_loss", "Val Loss"), ("val_accuracy", "Val Class Acc"),
            ("quality", "Embedding Quality"),
            ("silhouette", "Silhouette"), ("distance_ratio", "Distance Ratio"),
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
        tabs.addTab(self._charts_tab(), "Charts")
        tabs.addTab(self._reports_tab(), "Analysis Reports")
        tabs.addTab(self._console_tab(), "Console")
        tabs.addTab(self._training_tab(), "Training")
        tabs.currentChanged.connect(self.on_tab_changed)
        self.tabs = tabs
        return tabs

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
            "Locked. Only Epochs can be changed."
        )
        self.training_access_status.setObjectName("muted")
        access_layout.addWidget(self.training_access_status, 1, 0, 1, 5)
        outer.addWidget(access)

        top = QHBoxLayout()
        self.release_model_button = button("Release Model", self.release_model)
        top.addWidget(self.release_model_button)
        top.addStretch(1)
        outer.addLayout(top)
        grid = QGridLayout()
        groups = [
            ("Training Mode", ["TrainingMode"]),
            ("Priority 1. Base", ["Epochs", "BatchSize", "ImgDim", "ValidSplit", "Colour", "ChooseModeMl", "Device"]),
            ("Priority 2. Regularization", ["LearningRate", "WeightDecay", "DropoutRate1", "DropoutRate2", "DropoutRate3", "L2Regularization"]),
            ("Priority 3. Control", ["MonitorMetric", "EarlyStoppingPatience", "ReduceLRPatience", "ReduceLRFactor", "SaveBestOnly", "RestoreBestWeights"]),
            ("Priority 4. Large Datasets", ["UseEfficientLoader", "MaxBatchSize", "MaxImagesPerClass", "EfficientLoaderMinTotal", "EfficientLoaderMinClass", "AutoBatchSizeThreshold"]),
            ("Priority 5. Metric Learning", ["UseMetricLearning", "MetricLearningType", "EmbeddingDim", "TripletMargin", "CenterLossAlpha", "CenterLossFactor"]),
        ]
        spec_map = {item[0]: item for item in FIELD_SPECS}
        for index, (title, keys) in enumerate(groups):
            group = QGroupBox(title)
            form = QFormLayout(group)
            for key in keys:
                _, label, kind, options = spec_map[key]
                if kind == "combo":
                    field = QComboBox()
                    field.addItems(options or [])
                else:
                    field = QLineEdit()
                self.fields[key] = field
                form.addRow(label, field)
            grid.addWidget(group, index // 2, index % 2)
        self.fields["TrainingMode"].currentTextChanged.connect(self.apply_preset)
        self.set_training_unlocked(False)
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
        controls.addWidget(button("Delete Image", self.delete_image))
        controls.addWidget(button("Refresh", self.refresh_analysis_tree))
        layout.addLayout(controls)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.analysis_tree = QTreeWidget()
        self.analysis_tree.setHeaderLabels(["Folder / class", "Images"])
        self.analysis_tree.itemClicked.connect(self.analysis_tree_clicked)
        self.mosaic = QListWidget()
        self.mosaic.setViewMode(QListWidget.ViewMode.IconMode)
        self.mosaic.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.mosaic.setUniformItemSizes(True)
        self.mosaic.setSpacing(2)
        self.mosaic.setIconSize(QPixmap(180, 144).size())
        self.mosaic.setGridSize(QPixmap(190, 175).size())
        self.mosaic.itemClicked.connect(self.image_selected)
        split.addWidget(self.analysis_tree)
        split.addWidget(self.mosaic)
        split.setSizes([300, 900])
        layout.addWidget(split, 1)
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
        header.addWidget(button("Refresh Reports", self.refresh_reports))
        layout.addLayout(header)
        hint = QLabel("PNG reports loaded from feature_analysis and metric_learning_analysis.")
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

    def _console_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.console = QTextEdit("Console is waiting to start...")
        self.console.setReadOnly(True)
        self.console.setStyleSheet("font-family: Consolas;")
        layout.addWidget(self.console)
        return page

    def show_help(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("ML MicrOptik — Help Guide")
        dialog.setWindowIcon(QIcon(str(ROOT / "AI.ico")))
        dialog.resize(1120, 800)
        layout = QVBoxLayout(dialog)
        title = QLabel("ML MicrOptik Guide")
        title.setStyleSheet("font-size: 22px; font-weight: 800;")
        layout.addWidget(title)
        language_tabs = QTabWidget()
        language_tabs.setObjectName("helpLanguages")
        for language, sections in HELP_SECTIONS.items():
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
                if section_text == "__TRAINING_FIELDS__":
                    guide.setHtml(training_help_html(language))
                else:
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
                widget.addItem(text)
                index = widget.findText(text)
            widget.blockSignals(True)
            widget.setCurrentIndex(index)
            widget.blockSignals(False)
        else:
            widget.setText(text)

    def collect_settings(self) -> dict:
        return {key: self.widget_value(key) for key, *_ in FIELD_SPECS}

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
        for key, widget in self.fields.items():
            widget.setEnabled(unlocked or key == "Epochs")
        self.release_model_button.setEnabled(unlocked)
        self.change_training_password_button.setEnabled(unlocked)
        self.lock_training_button.setEnabled(unlocked)
        if unlocked:
            self.training_access_status.setText(
                "Unlocked. Advanced training settings are available."
            )
        else:
            self.training_access_status.setText(
                "Locked. Only Epochs can be changed."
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
        self.dataset.setText(state.get("dataset_path", ""))
        values = dict(state.get("settings") or {})
        self.training_password_hash = str(
            values.pop(TRAINING_PASSWORD_HASH_KEY, "") or ""
        )
        defaults = {
            "TrainingMode": "normal", "Epochs": 5, "BatchSize": 32, "ImgDim": 100,
            "ValidSplit": "0.1", "Colour": "RGB", "ChooseModeMl": "BalancedCNN",
            "Device": "C2S10", "LearningRate": "0.0005", "WeightDecay": "0.01",
            "DropoutRate1": "0.4", "DropoutRate2": "0.6", "DropoutRate3": "0.7",
            "L2Regularization": "0.01", "MonitorMetric": "val_loss",
            "EarlyStoppingPatience": 10, "ReduceLRPatience": 5, "ReduceLRFactor": "0.5",
            "SaveBestOnly": "True", "RestoreBestWeights": "True",
            "UseEfficientLoader": "True", "MaxBatchSize": 64, "MaxImagesPerClass": 0,
            "EfficientLoaderMinTotal": 10000, "EfficientLoaderMinClass": 1000,
            "AutoBatchSizeThreshold": 15000, "UseMetricLearning": "False",
            "MetricLearningType": "triplet", "EmbeddingDim": 128,
            "TripletMargin": "0.5", "CenterLossAlpha": "0.5", "CenterLossFactor": "0.003",
        }
        defaults.update(values)
        for key, value in defaults.items():
            self.set_widget_value(key, value)

    def browse_dataset(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select dataset folder", self.dataset.text() or str(ROOT))
        if selected:
            self.dataset.setText(selected)

    def save_settings(self) -> None:
        settings = self.collect_settings()
        if self.training_password_hash:
            settings[TRAINING_PASSWORD_HASH_KEY] = self.training_password_hash
        result = backend.save_settings({
            "dataset_path": self.dataset.text().strip(),
            "settings": settings,
            "use_loader_path": False,
        })
        self.status.setPlainText(result.get("status", "Settings saved"))
        self.refresh_analysis_tree()

    def apply_preset(self, mode: str) -> None:
        if mode == "user":
            return
        for key, value in PRESETS.get(mode, {}).items():
            self.set_widget_value(key, value)

    def start_training(self) -> None:
        self.save_settings()
        result = backend.start_training(self.collect_settings())
        self.status.setPlainText(result.get("message", "Training requested"))
        if not result.get("ok"):
            QMessageBox.warning(self, "ML MicrOptik", result.get("message", "Training could not start."))

    def release_model(self) -> None:
        backend.release_model_resources()
        self.status.setPlainText("Model resources released")

    def refresh_state(self) -> None:
        state = backend.state_dict()
        self.status_pill.setText(state.get("status", "Ready"))
        self.status.setPlainText(state.get("progress") or state.get("status", ""))
        progress = int(float(state.get("progress_value") or 0))
        self.progress.setValue(max(0, min(100, progress)))
        metrics = state.get("metrics") or {}
        quality_summary = state.get("model_quality") or {}
        quality_value = quality_summary.get("embedding_quality")
        try:
            quality_display = f"{float(quality_value) * 100:.2f}%"
        except (TypeError, ValueError):
            quality_display = "—"
        values = {
            "eta": state.get("eta") or "—",
            "epoch": state.get("epoch_info") or "—",
            "percent": f"{progress}%",
            "loss": metrics.get("loss", "—"),
            "accuracy": metrics.get("accuracy", "—"),
            "val_loss": metrics.get("val_loss", "—"),
            "val_accuracy": metrics.get("val_accuracy", "—"),
            "quality": quality_display,
            "silhouette": quality_summary.get("silhouette", "—"),
            "distance_ratio": quality_summary.get("distance_ratio", "—"),
        }
        captions = {
            "eta": "ETA", "epoch": "Epoch", "percent": "Progress %",
            "loss": "Loss", "accuracy": "Train Class Acc", "val_loss": "Val Loss",
            "val_accuracy": "Val Class Acc", "quality": "Embedding Quality",
            "silhouette": "Silhouette", "distance_ratio": "Distance Ratio",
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
        self.refresh_console()

    def refresh_console(self) -> None:
        text = backend.read_log()
        if text != self.last_log:
            self.last_log = text
            self.console.setPlainText(text)
            self.console.moveCursor(self.console.textCursor().MoveOperation.End)

    def refresh_analysis_tree(self) -> None:
        self.analysis_tree.clear()
        self.analysis_folder.clear()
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
        self.analysis_tree.expandAll()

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
        predictions = analysis.get("predictions") or {}
        self.analysis_tree.clear()
        for label in sorted(predictions, key=str.lower):
            images = predictions.get(label) or []
            item = QTreeWidgetItem([label, str(len(images))])
            item.setData(0, ROLE_PATH, label)
            item.setData(0, ROLE_KIND, "prediction")
            self.analysis_tree.addTopLevelItem(item)
        if self.analysis_tree.topLevelItemCount():
            first = self.analysis_tree.topLevelItem(0)
            self.analysis_tree.setCurrentItem(first)
            self.show_prediction_images(str(first.data(0, ROLE_PATH)))

    def image_selected(self, item: QListWidgetItem) -> None:
        self.selected_image = str(item.data(ROLE_PATH) or "")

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
        self.refresh_analysis_tree()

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
        base = Path(backend.STATE.dataset_path) if backend.STATE.dataset_path else None
        target_width = max(600, self.report_scroll.viewport().width() - 30)
        loaded = 0
        total_height = 16
        if base:
            for file_info in report.get("files", []):
                path = base / file_info["name"]
                pixmap = QPixmap(str(path))
                if pixmap.isNull():
                    continue
                card = QFrame()
                card.setObjectName("card")
                card_layout = QVBoxLayout(card)
                caption = QLabel(file_info["name"])
                caption.setStyleSheet("font-size: 14px; font-weight: 700; color: #e6edf3;")
                image = QLabel()
                image.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                scaled = pixmap.scaledToWidth(target_width, Qt.TransformationMode.SmoothTransformation)
                image.setPixmap(scaled)
                image.setFixedHeight(scaled.height())
                card_height = scaled.height() + 62
                card.setFixedHeight(card_height)
                card_layout.addWidget(caption)
                card_layout.addWidget(image)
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

    def on_tab_changed(self, index: int) -> None:
        name = self.tabs.tabText(index)
        if name == "Charts":
            self.refresh_charts()
        elif name == "Analysis Reports":
            self.refresh_reports()
        elif name == "Analysis":
            self.refresh_analysis_tree()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshot", action="store_true")
    args = parser.parse_args()
    application = QApplication(sys.argv)
    application.setApplicationName("ML MicrOptik")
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
