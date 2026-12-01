from __future__ import annotations

import csv
import html
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


AVERAGE_KEYS = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}


@dataclass(frozen=True)
class ReportSection:
    title: str
    html: str


@dataclass(frozen=True)
class InteractiveReport:
    title: str
    sections: tuple[ReportSection, ...]
    full_html: str
    output_path: Path
    localized_html: dict[str, str]
    localized_paths: dict[str, Path]


def _number(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return values
    for line in lines:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def _read_effective_split(root: Path, dataset_hash: str) -> dict:
    """Read the split that produced the current report, not unsaved UI values."""
    summary = _read_key_values(root / "Settings.txt")
    candidates: list[Path] = []
    configured_run = summary.get("RunDirectory")
    if configured_run:
        candidates.append(Path(configured_run) / "split_manifest.json")
    runs_root = root / "training_runs"
    if runs_root.is_dir():
        try:
            run_directories = sorted(
                (path for path in runs_root.iterdir() if path.is_dir()),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            run_directories = []
        candidates.extend(path / "split_manifest.json" for path in run_directories)

    selected_path: Path | None = None
    manifest: dict = {}
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        current = _read_json(candidate)
        if not current:
            continue
        if dataset_hash and current.get("dataset_sha256") != dataset_hash:
            continue
        manifest = current
        selected_path = candidate
        break

    rows = manifest.get("samples") if isinstance(manifest.get("samples"), list) else []
    counts = {"train": 0, "validation": 0, "test": 0}
    for row in rows:
        if isinstance(row, dict) and row.get("split") in counts:
            counts[row["split"]] += 1
    mode = str(manifest.get("split_mode") or summary.get("SplitMode") or "unknown")
    validation = _number(manifest.get("validation_split"), _number(summary.get("ValidSplit"), 0.1))
    test = _number(manifest.get("test_split"), _number(summary.get("TestSplit"), 0.1))
    train = max(0.0, 1.0 - validation - test)
    if mode.strip().lower() == "external_paths" and sum(counts.values()) > 0:
        count_total = sum(counts.values())
        train = counts["train"] / count_total
        validation = counts["validation"] / count_total
        test = counts["test"] / count_total
    return {
        "mode": mode,
        "validation": validation,
        "test": test,
        "train": train,
        "seed": manifest.get("random_seed", summary.get("RandomSeed", "unknown")),
        "group_source": summary.get("GroupSource", "parent_folder"),
        "group_regex": summary.get("GroupRegex", ""),
        "counts": counts,
        "manifest_path": selected_path,
    }


def _parse_embedding_summary(path: Path) -> tuple[dict[str, dict], list[tuple[str, str, float]]]:
    classes: dict[str, dict] = {}
    pairs: list[tuple[str, str, float]] = []
    if not path.is_file():
        return classes, pairs
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return classes, pairs
    class_pattern = re.compile(
        r"^(.*?): count=(\d+), intra_mean=([-+\d.eE]+), intra_std=([-+\d.eE]+)$"
    )
    pair_pattern = re.compile(r"^(.*?) <-> (.*?): ([-+\d.eE]+)$")
    for line in lines:
        class_match = class_pattern.match(line.strip())
        if class_match:
            name, count, mean, std = class_match.groups()
            classes[name] = {
                "count": int(count),
                "intra_mean": _number(mean),
                "intra_std": _number(std),
            }
            continue
        pair_match = pair_pattern.match(line.strip())
        if pair_match:
            left, right, distance = pair_match.groups()
            pairs.append((left, right, _number(distance)))
    return classes, pairs


def _read_confidence(path: Path) -> dict:
    correct: list[float] = []
    incorrect: list[float] = []
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                confidence = _number(row.get("confidence"), -1.0)
                if not 0 <= confidence <= 1:
                    continue
                is_correct = str(row.get("correct", "")).strip().lower() in {
                    "1", "true", "yes",
                }
                (correct if is_correct else incorrect).append(confidence)
    except OSError:
        return {}
    total = len(correct) + len(incorrect)
    return {
        "count": total,
        "correct_mean": sum(correct) / len(correct) if correct else None,
        "incorrect_mean": sum(incorrect) / len(incorrect) if incorrect else None,
        "high_confidence_errors": sum(value >= 0.80 for value in incorrect),
        "high_confidence_error_rate": (
            sum(value >= 0.80 for value in incorrect) / total if total else 0.0
        ),
        "low_confidence_rate": (
            sum(value < 0.60 for value in correct + incorrect) / total if total else 0.0
        ),
    }


def _severity_for_f1(f1: float) -> tuple[str, str]:
    if f1 >= 0.85:
        return "Добре", "good"
    if f1 >= 0.70:
        return "Прийнятно", "ok"
    if f1 >= 0.50:
        return "Потребує уваги", "warn"
    return "Критично", "bad"


def _page(title: str, body: str) -> str:
    return f"""<!doctype html><html><head><meta charset='utf-8'><style>
body {{ background:#0b0f14; color:#e6edf3; font-family:'Segoe UI',sans-serif; padding:18px; line-height:1.45; }}
h1,h2,h3 {{ color:#ffffff; }} h1 {{ margin-top:0; }}
.card {{ background:#161b22; border:1px solid #30363d; border-radius:12px; padding:14px; margin:10px 0; }}
.good {{ border-left:5px solid #22c55e; }} .ok {{ border-left:5px solid #4cc9f0; }}
.warn {{ border-left:5px solid #f59e0b; }} .bad {{ border-left:5px solid #ef4444; }}
.critical-note {{ color:#ff7b72; background:#2d1117; border:1px solid #ef4444; border-radius:10px; padding:14px; margin:12px 0; }}
.metric {{ display:inline-block; background:#21262d; border-radius:8px; padding:7px 10px; margin:3px; }}
table {{ border-collapse:collapse; width:100%; margin:10px 0; }}
th,td {{ border:1px solid #30363d; padding:7px; text-align:left; }} th {{ background:#21262d; }}
tr:nth-child(even) {{ background:#11161d; }} code {{ color:#79c0ff; }}
.status-good {{ background:#123524; color:#7ee787; font-weight:700; }}
.status-ok {{ background:#0c3440; color:#79d8ff; font-weight:700; }}
.status-warn {{ background:#3a2a08; color:#fbbf24; font-weight:700; }}
.status-bad {{ background:#3b1218; color:#ff7b72; font-weight:800; }}
tr.row-warn td {{ background:#241d0d; }} tr.row-bad td {{ background:#271116; }}
tr.row-warn td.status-warn {{ background:#5a3d00; }} tr.row-bad td.status-bad {{ background:#611923; }}
.legend-table {{ width:auto; margin:8px 0 12px; }} .legend-table td {{ padding:7px 14px; }}
ul,ol {{ padding-left:24px; }} .muted {{ color:#9da7b3; }}
</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>"""


def analyze_reports(model_root: str | Path) -> InteractiveReport:
    root = Path(model_root)
    classification_dir = root / "classification_report"
    feature_dir = root / "feature_analysis"
    payload = _read_json(classification_dir / "classification_report.json")
    report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
    class_names = [
        name for name, values in report.items()
        if name not in AVERAGE_KEYS and isinstance(values, dict)
    ]
    if not class_names:
        raise ValueError("Classification report is missing or contains no classes.")

    matrix = payload.get("confusion_matrix") or []
    if len(matrix) != len(class_names) or any(
        not isinstance(row, list) or len(row) != len(class_names) for row in matrix
    ):
        matrix = [[0 for _ in class_names] for _ in class_names]
    matrix = [[int(_number(value)) for value in row] for row in matrix]

    accuracy = _number(payload.get("accuracy"), _number(report.get("accuracy")))
    balanced = _number(payload.get("balanced_accuracy"), _number(report.get("macro avg", {}).get("recall")))
    total = int(_number(payload.get("count"), sum(sum(row) for row in matrix)))
    split_info = _read_effective_split(root, str(payload.get("dataset_sha256") or ""))
    supports = [_number(report[name].get("support")) for name in class_names]
    median_support = sorted(supports)[len(supports) // 2] if supports else 0
    positive_supports = [value for value in supports if value > 0]
    imbalance = max(positive_supports) / min(positive_supports) if positive_supports else 1.0
    largest_index = max(range(len(supports)), key=supports.__getitem__)
    smallest_index = min(
        (index for index, value in enumerate(supports) if value > 0),
        key=supports.__getitem__,
        default=largest_index,
    )
    largest_class = class_names[largest_index]
    smallest_class = class_names[smallest_index]
    largest_support = int(supports[largest_index])
    smallest_support = int(supports[smallest_index])

    good: list[str] = []
    issues: list[tuple[str, str]] = []
    actions: list[tuple[int, str, str]] = []
    if balanced >= 0.85:
        good.append(f"Збалансована точність {_percent(balanced)} — модель стабільна між класами.")
    elif balanced >= 0.70:
        good.append(f"Збалансована точність {_percent(balanced)} є робочою базою для подальшого покращення.")
    else:
        issues.append(("bad", f"Збалансована точність лише {_percent(balanced)}."))
        actions.append((1, "Підвищити якість слабких класів", "Почати з класів із найнижчим F1 та найбільшими взаємними плутаннями."))
    if abs(balanced - accuracy) >= 0.08:
        issues.append(("warn", f"Accuracy {_percent(accuracy)} і balanced accuracy {_percent(balanced)} помітно різняться — розподіл класів впливає на загальну оцінку."))
    if imbalance >= 8:
        issues.append(("bad", f"Дисбаланс семплів дуже високий: співвідношення найбільшого і найменшого класу {imbalance:.1f}:1."))
        actions.append((1, "Вирівняти навчальні дані", "Додати реальні семпли малих класів; використовувати class weights або контрольований oversampling без дублювання груп між train/validation/test."))
    elif imbalance >= 3:
        issues.append(("warn", f"Класи незбалансовані: співвідношення найбільшого і найменшого — {imbalance:.1f}:1."))

    class_rows: list[str] = []
    weak_classes: list[tuple[float, str]] = []
    for index, name in enumerate(class_names):
        values = report[name]
        precision = _number(values.get("precision"))
        recall = _number(values.get("recall"))
        f1 = _number(values.get("f1-score"))
        support = int(_number(values.get("support")))
        predicted = sum(row[index] for row in matrix)
        status, css = _severity_for_f1(f1)
        notes: list[str] = []
        if support < max(30, median_support * 0.25):
            notes.append("мало тестових семплів")
            actions.append((2, f"Додати семпли класу {name}", f"Зараз support={support}. Додати різні партії, освітлення, положення і складні граничні приклади; не створювати test-копії augmentation-ом."))
        if precision + 0.12 < recall:
            notes.append("багато false positive")
            actions.append((2, f"Зменшити хибні спрацювання {name}", "Переглянути зображення інших класів, які модель називає цим класом; додати їх як hard negatives і уточнити візуальну межу класу."))
        if recall + 0.12 < precision:
            notes.append("модель пропускає цей клас")
            actions.append((2, f"Підвищити recall класу {name}", "Додати варіативні реальні приклади цього класу та перевірити, у які класи переходять пропущені семпли."))
        if f1 < 0.70:
            weak_classes.append((f1, name))
        if predicted > support * 1.35 and support:
            notes.append(f"передбачень забагато ({predicted} проти {support})")
        elif predicted < support * 0.65:
            notes.append(f"передбачень замало ({predicted} проти {support})")
        class_rows.append(
            f"<tr class='row-{css}'><td>{html.escape(name)}</td><td>{support}</td><td>{predicted}</td>"
            f"<td>{_percent(precision)}</td><td>{_percent(recall)}</td><td>{_percent(f1)}</td>"
            f"<td class='status-{css}'>{status}</td><td>{html.escape('; '.join(notes) or 'без явних проблем')}</td></tr>"
        )
        if f1 >= 0.85 and support >= 30:
            good.append(f"Клас {name}: F1={_percent(f1)}, precision={_percent(precision)}, recall={_percent(recall)}.")

    confusions: list[tuple[float, int, str, str]] = []
    for actual_index, actual_name in enumerate(class_names):
        row_total = sum(matrix[actual_index])
        if not row_total:
            continue
        for predicted_index, predicted_name in enumerate(class_names):
            if actual_index == predicted_index:
                continue
            count = matrix[actual_index][predicted_index]
            if count:
                confusions.append((count / row_total, count, actual_name, predicted_name))
    confusions.sort(reverse=True)
    confusion_rows = []
    for rate, count, actual, predicted in confusions[:12]:
        confusion_rows.append(
            f"<tr><td>{html.escape(actual)}</td><td>{html.escape(predicted)}</td><td>{count}</td><td>{_percent(rate)}</td></tr>"
        )
        if rate >= 0.08:
            actions.append((1, f"Розібрати пару {actual} → {predicted}", f"{count} семплів ({_percent(rate)}) переходять у {predicted}. Перевірити розмітку цих файлів, вирівнювання ROI та додати hard examples для обох класів."))

    confidence = _read_confidence(classification_dir / "test_predictions.csv")
    if confidence:
        high_errors = int(confidence["high_confidence_errors"])
        if high_errors:
            issues.append(("bad" if confidence["high_confidence_error_rate"] >= 0.03 else "warn", f"Є {high_errors} помилок із впевненістю ≥80%. Це пріоритетні кандидати для перевірки розмітки, ROI та preprocessing."))
            actions.append((1, "Перевірити впевнені помилки", "Відсортувати test_predictions.csv за correct=0 і confidence за спаданням. Спочатку перевірити помилки ≥80%: неправильна мітка, обрізаний дефект, фон або систематична схожість класів."))
        elif confidence.get("incorrect_mean") is not None:
            good.append("Модель не робить помилок із високою впевненістю ≥80%.")

    embedding_metrics = _read_json(feature_dir / "embedding_metrics.json")
    silhouette = embedding_metrics.get("silhouette_true_labels")
    embedding_classes, embedding_pairs = _parse_embedding_summary(feature_dir / "summary.txt")
    feature_notes: list[str] = []
    if silhouette is not None:
        silhouette_value = _number(silhouette)
        if silhouette_value >= 0.50:
            feature_notes.append(f"Silhouette={silhouette_value:.3f}: класи добре розділені у feature-просторі.")
            good.append(f"Embedding-кластери добре розділені (silhouette={silhouette_value:.3f}).")
        elif silhouette_value >= 0.20:
            feature_notes.append(f"Silhouette={silhouette_value:.3f}: розділення класів помірне, є перекриття.")
            issues.append(("warn", f"Embedding silhouette={silhouette_value:.3f}: частина класів перекривається."))
        else:
            feature_notes.append(f"Silhouette={silhouette_value:.3f}: класи майже не формують окремих кластерів.")
            issues.append(("bad", f"Embedding silhouette={silhouette_value:.3f}: ознаки класів сильно перекриваються."))
            actions.append((1, "Покращити розділення ознак", "Перевірити однорідність ROI і розмітку, прибрати фонові підказки, додати складні пари класів; після очищення розглянути fine-tuning або metric-learning loss."))

    pair_rows: list[str] = []
    pair_scores: list[tuple[float, str, str, float]] = []
    for left, right, distance in embedding_pairs:
        left_intra = _number(embedding_classes.get(left, {}).get("intra_mean"))
        right_intra = _number(embedding_classes.get(right, {}).get("intra_mean"))
        spread = (left_intra + right_intra) / 2
        ratio = distance / spread if spread > 0 else float("inf")
        pair_scores.append((ratio, left, right, distance))
    for ratio, left, right, distance in sorted(pair_scores)[:10]:
        level = "bad" if ratio < 1 else "warn" if ratio < 1.5 else "ok"
        pair_rows.append(f"<tr><td>{html.escape(left)}</td><td>{html.escape(right)}</td><td>{distance:.3f}</td><td class='{level}'>{ratio:.2f}</td></tr>")
    if pair_scores and min(pair_scores)[0] < 1:
        _, left, right, _ = min(pair_scores)
        actions.append((1, f"Перевірити візуальну межу {left} / {right}", "Центри цих класів ближчі, ніж типовий внутрішньокласовий розкид. Переглянути змішані й прикордонні семпли та зафіксувати чіткі правила розмітки."))

    weak_classes.sort()
    if weak_classes:
        issues.append(("bad", "Найслабші класи за F1: " + ", ".join(f"{name} ({_percent(score)})" for score, name in weak_classes[:5]) + "."))

    # Remove repeated actions while preserving priority and order.
    unique_actions: list[tuple[int, str, str]] = []
    seen_titles: set[str] = set()
    for action in sorted(actions, key=lambda item: item[0]):
        if action[1] not in seen_titles:
            seen_titles.add(action[1])
            unique_actions.append(action)

    overview = (
        "<div class='card ok'><table><tr>"
        f"<th>Samples</th><th>Classes</th><th>Accuracy</th><th>Balanced accuracy</th><th>Imbalance</th></tr><tr>"
        f"<td>{total}</td><td>{len(class_names)}</td><td>{_percent(accuracy)}</td>"
        f"<td>{_percent(balanced)}</td><td>{imbalance:.1f}:1</td></tr></table></div>"
        "<p class='muted'>Звіт сформовано з classification report, confusion matrices, confidence distribution та embedding metrics. Висновки залежать від якості незалежного test split.</p>"
    )
    split_mode = split_info["mode"].strip().lower()
    split_counts = split_info["counts"]
    manifest_path = split_info.get("manifest_path")
    source_text = str(manifest_path) if manifest_path else "Settings.txt (split manifest not found)"
    if split_mode == "group":
        group_source = split_info["group_source"]
        if group_source == "parent_folder":
            mode_explanation = (
                "Режим group бере ID групи з першої вкладеної папки всередині папки класу. "
                "Усі файли цієї групи залишаються разом. Якщо файли лежать безпосередньо в папці класу без групових підпапок, кожен файл стає окремою групою і захист серії не спрацьовує."
            )
        else:
            mode_explanation = (
                "Режим group визначає серію з імені файла через GroupRegex і не дозволяє одній групі потрапити у різні частини датасету."
            )
        mode_class = "good"
    elif split_mode == "stratified_random":
        mode_explanation = (
            "Режим stratified_random випадково ділить окремі зображення, зберігаючи приблизну частку кожного класу. "
            "Він не розпізнає фізичні об’єкти, серії або партії, тому пов’язані кадри можуть опинитися і в train, і у validation/test."
        )
        mode_class = "bad"
    elif split_mode == "external_paths":
        mode_explanation = (
            "Режим external_paths використовує окремі активовані каталоги validation/test. "
            "Фактичні частки нижче обчислені з manifest, бо зовнішні набори можуть мати інший розмір, ніж train."
        )
        mode_class = "good"
    else:
        mode_explanation = "Режим поділу не вдалося визначити з артефактів тренування."
        mode_class = "warn"

    actual_counts_html = ""
    if any(split_counts.values()):
        actual_counts_html = (
            f"<p>Фактично записано у manifest: <b>train={split_counts['train']}</b>, "
            f"<b>validation={split_counts['validation']}</b>, <b>test={split_counts['test']}</b>.</p>"
        )
    test_split_html = (
        f"<div class='card {mode_class}'><h3>Фактичний поділ, використаний для цього звіту</h3>"
        f"<p><b>SplitMode={html.escape(split_info['mode'])}; Train={_percent(split_info['train'])}; "
        f"ValidSplit={_percent(split_info['validation'])}; TestSplit={_percent(split_info['test'])}; "
        f"RandomSeed={html.escape(str(split_info['seed']))}.</b></p>"
        f"{actual_counts_html}<p>{html.escape(mode_explanation)}</p>"
        f"<p class='muted'>Джерело фактичного поділу: {html.escape(source_text)}</p></div>"
        "<div class='card ok'><h3>Що таке незалежний test split</h3>"
        "<p><b>Test split</b> — це окрема частина реальних зображень, яку модель не бачить під час навчання, підбору параметрів і вибору найкращої епохи. "
        "Вона використовується для фінальної чесної перевірки на нових даних.</p>"
        "<ul><li>Для справді незалежної оцінки зображення одного фізичного об’єкта, серії або партії мають залишатися в одному split. Це гарантується лише коректно налаштованим group-поділом.</li>"
        "<li>Повороти, crop, зміна яскравості та інші augmentation-копії одного кадру не є незалежними тестовими прикладами.</li>"
        "<li>Якщо test використовувався для підбору моделі або порогів багато разів, він фактично стає validation-набором; для фінальної оцінки потрібен новий test.</li></ul></div>"
        "<div class='card'><h3>Train, Validation і Test — у чому різниця</h3>"
        "<table><tr><th>Частина</th><th>Для чого використовується</th><th>Що модель із нею робить</th></tr>"
        "<tr><td><b>Train</b></td><td>Навчання ознак і ваг моделі.</td><td>Бачить багато разів; за помилкою train optimizer змінює ваги.</td></tr>"
        "<tr><td><b>Validation / ValidSplit</b></td><td>Контроль після кожної епохи, вибір найкращої епохи, learning rate, архітектури та інших налаштувань.</td><td>Ваги безпосередньо не навчаються на validation, але його результат впливає на вибір моделі, тому це не фінальний незалежний тест.</td></tr>"
        "<tr><td><b>Test / TestSplit</b></td><td>Один фінальний звіт: accuracy, balanced accuracy, confusion matrix, precision, recall і F1.</td><td>Не повинен впливати на навчання, вибір епохи або налаштування. Його відкривають після завершення вибору моделі.</td></tr></table>"
        "<p><b>ValidSplit і TestSplit — це частки від усього датасету, а Train = 1 − ValidSplit − TestSplit.</b> Наприклад, ValidSplit=0.2 і TestSplit=0.1 дають 70% train, 20% validation та 10% test.</p></div>"
        "<div class='card'><h3>Скільки потрібно зображень</h3>"
        "<p>Для класифікації потрібно щонайменше <b>2 класи</b>, але універсального мінімуму зображень не існує: він залежить від різноманітності дефекту, камери, освітлення та партій.</p>"
        "<ul><li><b>Менше 30 незалежних test-зображень на клас</b> — оцінка дуже нестабільна і придатна лише як попередня.</li>"
        "<li><b>50–100 test-зображень на клас</b> — практичний мінімум для робочого порівняння.</li>"
        "<li><b>100–300+ test-зображень на клас</b> — бажано для відповідальних виробничих висновків, особливо для рідкісних дефектів.</li>"
        "<li>Для навчання орієнтир — хоча б 100 різноманітних незалежних об’єктів на клас для прототипу та 300+ для стабільнішої моделі; складні класи можуть потребувати значно більше.</li></ul>"
        "<p>Орієнтовне співвідношення кількості між найбільшим і найменшим класом: <b>до 3:1 — добре</b>, <b>до 5:1 — допустимо</b>, <b>понад 10:1 — критичний дисбаланс</b>. Це не жорсткий закон, а сигнал для аудиту.</p></div>"
        "<div class='critical-note'><h3>Небезпека нерівномірного test split</h3>"
        "<p>Приклад <b>3000 зображень одного класу проти 30 іншого</b> технічно можливий, але загальна accuracy буде майже повністю визначатися великим класом. "
        "Для класу з 30 зображеннями одна помилка змінює recall приблизно на 3.3 процентного пункту, а три помилки — вже на 10 пунктів. "
        "Через це precision, recall, F1 і confusion matrix малого класу нестабільні, а серйозна помилка рідкісного класу може бути прихована високою загальною accuracy.</p>"
        f"<p><b>У поточному test split:</b> {html.escape(largest_class)} = {largest_support}, "
        f"{html.escape(smallest_class)} = {smallest_support}; співвідношення <b>{imbalance:.1f}:1</b>. "
        "Не дублюйте малий test-клас і не додавайте до нього augmentation-копії. Зберіть нові незалежні об’єкти. "
        "Якщо рідкісний клас справді рідкісний у виробництві, корисно мати два тести: стратифікований для надійної оцінки кожного класу та окремий production-distribution test для реальної загальної частоти помилок.</p></div>"
    )
    good_html = "".join(f"<div class='card good'>{html.escape(item)}</div>" for item in good) or "<div class='card warn'>Сильні сторони не підтверджені поточними метриками.</div>"
    issues_html = "".join(f"<div class='card {level}'>{html.escape(text)}</div>" for level, text in issues) or "<div class='card good'>Критичних проблем за доступними метриками не виявлено.</div>"
    legend_uk = "<table class='legend-table'><tr><td class='status-good'>Добре</td><td class='status-ok'>Прийнятно</td><td class='status-warn'>Потребує уваги</td><td class='status-bad'>Критично</td></tr></table>"
    classes_html = legend_uk + "<table><tr><th>Клас</th><th>Actual</th><th>Predicted</th><th>Precision</th><th>Recall</th><th>F1</th><th>Стан</th><th>Діагноз</th></tr>" + "".join(class_rows) + "</table>"
    confusion_html = "<table><tr><th>Actual</th><th>Predicted</th><th>Помилок</th><th>Частка actual-класу</th></tr>" + "".join(confusion_rows) + "</table>"
    confidence_html = "<div class='card'>Дані confidence відсутні.</div>"
    if confidence:
        correct_mean = confidence.get("correct_mean")
        incorrect_mean = confidence.get("incorrect_mean")
        confidence_html = (
            f"<div class='card'><span class='metric'>Correct mean: {_percent(correct_mean) if correct_mean is not None else 'n/a'}</span>"
            f"<span class='metric'>Incorrect mean: {_percent(incorrect_mean) if incorrect_mean is not None else 'n/a'}</span>"
            f"<span class='metric'>High-confidence errors: {confidence['high_confidence_errors']}</span>"
            f"<span class='metric'>Confidence &lt;60%: {_percent(confidence['low_confidence_rate'])}</span></div>"
        )
    feature_html = "".join(f"<div class='card'>{html.escape(note)}</div>" for note in feature_notes)
    if pair_rows:
        feature_html += "<h3>Найближчі пари класів</h3><p class='muted'>Коефіцієнт = відстань між центрами / середній внутрішньокласовий розкид. Менше 1 — сильне перекриття.</p><table><tr><th>Клас A</th><th>Клас B</th><th>Відстань</th><th>Коефіцієнт</th></tr>" + "".join(pair_rows) + "</table>"
    if not feature_html:
        feature_html = "<div class='card warn'>Embedding metrics відсутні. Запустіть повний аналіз ознак.</div>"
    smallest_classes = sorted(zip(supports, class_names))[:3]
    weakest_text = ", ".join(
        f"{name} ({_percent(score)})" for score, name in weak_classes[:4]
    )
    confused_text = ", ".join(
        f"{actual}→{predicted} ({_percent(rate)})"
        for rate, _count, actual, predicted in confusions[:3]
    )
    concise_ua: list[tuple[str, str]] = []
    concise_en: list[tuple[str, str]] = []
    if imbalance >= 5:
        small_ua = ", ".join(f"{name}={int(count)}" for count, name in smallest_classes)
        concise_ua.append(("Збалансувати дані", f"Додати незалежні зображення малих класів: {small_ua}. Не дублювати test-зображення."))
        concise_en.append(("Balance the data", f"Add independent images for the smallest classes: {small_ua}. Do not duplicate test images."))
    if weakest_text:
        concise_ua.append(("Виправити найслабші класи", f"Пріоритет за F1: {weakest_text}. Перевірити розмітку, ROI та додати hard examples."))
        concise_en.append(("Fix the weakest classes", f"F1 priority: {weakest_text}. Review labels and ROI, then add hard examples."))
    if confused_text:
        concise_ua.append(("Розібрати головні плутання", f"{confused_text}. Перевірити помилкові файли та уточнити межі між класами."))
        concise_en.append(("Review the main confusions", f"{confused_text}. Inspect the failed files and clarify the class boundaries."))
    if confidence and confidence.get("high_confidence_errors"):
        error_count = int(confidence["high_confidence_errors"])
        concise_ua.append(("Перевірити впевнені помилки", f"Переглянути {error_count} помилок із confidence ≥80%: мітка, ROI, preprocessing."))
        concise_en.append(("Audit confident errors", f"Review {error_count} errors with confidence ≥80%: label, ROI and preprocessing."))
    if silhouette is not None and _number(silhouette) < 0.20:
        concise_ua.append(("Покращити розділення ознак", "Очистити змішані класи й фон; після цього виконати fine-tuning або metric learning."))
        concise_en.append(("Improve feature separation", "Clean overlapping classes and background bias; then use fine-tuning or metric learning."))
    if not concise_ua:
        concise_ua.append(("Продовжити контроль", "Перевірити модель на новій незалежній виробничій партії."))
        concise_en.append(("Continue validation", "Test the model on a new independent production batch."))
    action_html = "<ol>" + "".join(
        f"<li><div class='card warn'><b>{html.escape(title)}</b> — {html.escape(details)}</div></li>"
        for title, details in concise_ua[:5]
    ) + "</ol>"
    action_html_en = "<ol>" + "".join(
        f"<li><div class='card warn'><b>{html.escape(title)}</b> — {html.escape(details)}</div></li>"
        for title, details in concise_en[:5]
    ) + "</ol>"

    sections_uk = (
        ReportSection("Огляд", overview),
        ReportSection("Test split і баланс", test_split_html),
        ReportSection("Що добре", good_html),
        ReportSection("Що погано", issues_html),
        ReportSection("Аналіз класів", classes_html),
        ReportSection("Помилки між класами", confusion_html),
        ReportSection("Впевненість", confidence_html),
        ReportSection("Embedding та схожість", feature_html),
        ReportSection("План покращення", action_html),
    )

    overview_en = (
        "<div class='card ok'><table><tr><th>Samples</th><th>Classes</th><th>Accuracy</th><th>Balanced accuracy</th><th>Imbalance</th></tr><tr>"
        f"<td>{total}</td><td>{len(class_names)}</td><td>{_percent(accuracy)}</td><td>{_percent(balanced)}</td><td>{imbalance:.1f}:1</td></tr></table></div>"
        "<p class='muted'>Built from the classification report, confusion matrices, confidence distribution and embedding metrics. Conclusions depend on an independent test split.</p>"
    )
    if split_mode == "group":
        mode_en = "Group mode keeps a correctly defined group in one split. With parent_folder, files must be inside group subfolders; flat files are treated as separate groups."
    elif split_mode == "stratified_random":
        mode_en = "Stratified random mode splits individual images while preserving class proportions. It does not protect physical objects, series or batches, so related frames may leak across splits."
    elif split_mode == "external_paths":
        mode_en = "External paths mode uses separately enabled validation/test folders. The displayed fractions are calculated from manifest counts because external datasets can have a different size from train."
    else:
        mode_en = "The split mode could not be confirmed from the training artifacts."
    actual_counts_en = ""
    if any(split_counts.values()):
        actual_counts_en = f"<p>Manifest counts: <b>train={split_counts['train']}</b>, <b>validation={split_counts['validation']}</b>, <b>test={split_counts['test']}</b>.</p>"
    test_split_en = (
        f"<div class='card {mode_class}'><h3>Effective split used by this report</h3>"
        f"<p><b>SplitMode={html.escape(split_info['mode'])}; Train={_percent(split_info['train'])}; ValidSplit={_percent(split_info['validation'])}; TestSplit={_percent(split_info['test'])}; RandomSeed={html.escape(str(split_info['seed']))}.</b></p>"
        f"{actual_counts_en}<p>{html.escape(mode_en)}</p><p class='muted'>Source: {html.escape(source_text)}</p></div>"
        "<div class='card ok'><h3>What is an independent test split?</h3><p>It contains real images not used to train weights, tune settings or choose the best epoch. It provides the final honest check on new data.</p>"
        "<ul><li>Images from one physical object, series or batch must stay in one split; only a correctly configured group split guarantees this.</li>"
        "<li>Rotations, crops, brightness changes and other augmented copies are not independent test examples.</li>"
        "<li>If test data is repeatedly used to tune the model or thresholds, it becomes validation data; use a new final test.</li></ul></div>"
        "<div class='card'><h3>Train, Validation and Test</h3><table><tr><th>Part</th><th>Purpose</th><th>How the model uses it</th></tr>"
        "<tr><td><b>Train</b></td><td>Learns features and model weights.</td><td>Seen repeatedly; the optimizer updates weights from train errors.</td></tr>"
        "<tr><td><b>Validation / ValidSplit</b></td><td>Checks every epoch and selects the epoch, learning rate, architecture and settings.</td><td>Does not directly train weights, but influences model selection, so it is not the final independent test.</td></tr>"
        "<tr><td><b>Test / TestSplit</b></td><td>Produces final accuracy, balanced accuracy, confusion matrix, precision, recall and F1.</td><td>Must not affect training, epoch selection or tuning.</td></tr></table>"
        "<p><b>ValidSplit and TestSplit are fractions of the full dataset; Train = 1 − ValidSplit − TestSplit.</b> Example: 0.2 validation and 0.1 test produce 70% train, 20% validation and 10% test.</p></div>"
        "<div class='card'><h3>How many images are needed?</h3>"
        "<p>Classification requires at least <b>2 classes</b>, but no universal image minimum exists; it depends on defect variability, camera, lighting and batches.</p>"
        "<ul><li><b>Below 30 independent test images per class</b> — very unstable, preliminary only.</li>"
        "<li><b>50–100 test images per class</b> — a practical minimum for comparison.</li>"
        "<li><b>100–300+ test images per class</b> — preferred for production conclusions.</li>"
        "<li>For training, use at least 100 diverse independent objects per class for a prototype and preferably 300+ for a stable model.</li></ul>"
        "<p>Suggested largest-to-smallest class ratio: <b>up to 3:1 — good</b>, <b>up to 5:1 — workable</b>, <b>over 10:1 — critical imbalance</b>.</p></div>"
        "<div class='critical-note'><h3>Uneven test split risk</h3>"
        "<p><b>3000 images in one class versus 30 in another</b> is technically possible, but overall accuracy is dominated by the large class. With 30 images, one error changes recall by about 3.3 percentage points and three errors by 10 points.</p>"
        f"<p><b>Current test:</b> {html.escape(largest_class)}={largest_support}, {html.escape(smallest_class)}={smallest_support}, ratio <b>{imbalance:.1f}:1</b>. Collect independent samples; never balance test by duplicating or augmenting test images. For naturally rare classes, keep a stratified diagnostic test and a separate production-distribution test.</p></div>"
    )
    strong_classes = [
        name for name in class_names
        if _number(report[name].get("f1-score")) >= 0.85
        and _number(report[name].get("support")) >= 30
    ]
    good_en_items: list[tuple[str, str]] = []
    if balanced >= 0.85:
        good_en_items.append(("good", f"Balanced accuracy {_percent(balanced)}; performance is stable across classes."))
    elif balanced >= 0.70:
        good_en_items.append(("good", f"Balanced accuracy {_percent(balanced)} is a workable improvement baseline."))
    for name in strong_classes:
        good_en_items.append((
            "good",
            f"Class {name}: F1={_percent(_number(report[name].get('f1-score')))}, precision={_percent(_number(report[name].get('precision')))}, recall={_percent(_number(report[name].get('recall')))}.",
        ))
    if silhouette is not None and _number(silhouette) >= 0.50:
        good_en_items.append(("good", f"Embedding clusters are well separated (silhouette={_number(silhouette):.3f})."))
    good_en = "".join(
        f"<div class='card {level}'>{html.escape(text)}</div>"
        for level, text in good_en_items
    ) or "<div class='card warn'>The current metrics do not confirm a clear strength.</div>"
    weak_en = ", ".join(f"{name} ({_percent(score)})" for score, name in weak_classes[:5])
    issues_en_items: list[tuple[str, str]] = []
    if balanced < 0.70:
        issues_en_items.append(("bad", f"Balanced accuracy is only {_percent(balanced)}."))
    if abs(balanced - accuracy) >= 0.08:
        issues_en_items.append(("warn", f"Accuracy {_percent(accuracy)} and balanced accuracy {_percent(balanced)} differ substantially; class distribution affects the overall score."))
    if imbalance >= 8:
        issues_en_items.append(("bad", f"Sample imbalance is very high: largest-to-smallest class ratio {imbalance:.1f}:1."))
    elif imbalance >= 3:
        issues_en_items.append(("warn", f"Classes are imbalanced: largest-to-smallest ratio {imbalance:.1f}:1."))
    if confidence and confidence.get("high_confidence_errors"):
        issues_en_items.append(("bad" if confidence["high_confidence_error_rate"] >= 0.03 else "warn", f"There are {int(confidence['high_confidence_errors'])} errors with confidence ≥80%. Review labels, ROI and preprocessing first."))
    if silhouette is not None:
        silhouette_value = _number(silhouette)
        if silhouette_value < 0.20:
            issues_en_items.append(("bad", f"Embedding silhouette={silhouette_value:.3f}; class features overlap strongly."))
        elif silhouette_value < 0.50:
            issues_en_items.append(("warn", f"Embedding silhouette={silhouette_value:.3f}; some classes overlap."))
    if weak_en:
        issues_en_items.append(("bad", f"Weakest F1 classes: {weak_en}."))
    issues_en = "".join(
        f"<div class='card {level}'>{html.escape(text)}</div>"
        for level, text in issues_en_items
    ) or "<div class='card good'>No critical issue was detected in the available metrics.</div>"
    class_rows_en: list[str] = []
    for index, name in enumerate(class_names):
        values = report[name]
        precision = _number(values.get("precision")); recall = _number(values.get("recall")); f1 = _number(values.get("f1-score")); support = int(_number(values.get("support")))
        predicted = sum(row[index] for row in matrix)
        if f1 >= 0.85: status_en, css = "Good", "good"
        elif f1 >= 0.70: status_en, css = "Acceptable", "ok"
        elif f1 >= 0.50: status_en, css = "Needs attention", "warn"
        else: status_en, css = "Critical", "bad"
        notes_en = []
        if support < max(30, median_support * 0.25): notes_en.append("too few test samples")
        if precision + 0.12 < recall: notes_en.append("many false positives")
        if recall + 0.12 < precision: notes_en.append("class is often missed")
        if predicted > support * 1.35 and support: notes_en.append(f"too many predictions ({predicted} vs {support})")
        elif predicted < support * 0.65: notes_en.append(f"too few predictions ({predicted} vs {support})")
        class_rows_en.append(f"<tr class='row-{css}'><td>{html.escape(name)}</td><td>{support}</td><td>{predicted}</td><td>{_percent(precision)}</td><td>{_percent(recall)}</td><td>{_percent(f1)}</td><td class='status-{css}'>{status_en}</td><td>{html.escape('; '.join(notes_en) or 'no obvious issue')}</td></tr>")
    legend_en = "<table class='legend-table'><tr><td class='status-good'>Good</td><td class='status-ok'>Acceptable</td><td class='status-warn'>Needs attention</td><td class='status-bad'>Critical</td></tr></table>"
    classes_en = legend_en + "<table><tr><th>Class</th><th>Actual</th><th>Predicted</th><th>Precision</th><th>Recall</th><th>F1</th><th>Status</th><th>Diagnosis</th></tr>" + "".join(class_rows_en) + "</table>"
    confusion_en = "<table><tr><th>Actual</th><th>Predicted</th><th>Errors</th><th>Actual-class share</th></tr>" + "".join(
        f"<tr><td>{html.escape(actual)}</td><td>{html.escape(predicted)}</td><td>{count}</td><td>{_percent(rate)}</td></tr>"
        for rate, count, actual, predicted in confusions[:12]
    ) + "</table>"
    feature_en = "<div class='card'>Embedding metrics are unavailable.</div>"
    if silhouette is not None:
        feature_en = f"<div class='card'>Silhouette={_number(silhouette):.3f}. Values near zero indicate strong class overlap.</div>"
    if pair_rows:
        feature_en += "<h3>Closest class pairs</h3><p class='muted'>Ratio = center distance / mean within-class spread. Below 1 means strong overlap.</p><table><tr><th>Class A</th><th>Class B</th><th>Distance</th><th>Ratio</th></tr>" + "".join(pair_rows) + "</table>"
    sections_en = (
        ReportSection("Overview", overview_en), ReportSection("Test split and balance", test_split_en),
        ReportSection("What is good", good_en), ReportSection("What needs attention", issues_en),
        ReportSection("Class analysis", classes_en), ReportSection("Class confusions", confusion_en),
        ReportSection("Confidence", confidence_html), ReportSection("Embedding and similarity", feature_en),
        ReportSection("Improvement plan", action_html_en),
    )

    def render(title: str, sections: tuple[ReportSection, ...]) -> str:
        navigation = "<p>" + " · ".join(f"<a href='#{index}'>{html.escape(section.title)}</a>" for index, section in enumerate(sections)) + "</p>"
        body = navigation + "".join(f"<h2 id='{index}'>{html.escape(section.title)}</h2>{section.html}" for index, section in enumerate(sections))
        return _page(title, body)

    title_en = "Interactive Model Graph Analysis"
    title_uk = "Інтерактивний аналіз графіків моделі"
    full_html_en = render(title_en, sections_en)
    full_html_uk = render(title_uk, sections_uk)
    output_path = classification_dir / "interactive_analysis_report.html"
    output_path_uk = classification_dir / "interactive_analysis_report_uk.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(full_html_en, encoding="utf-8")
    output_path_uk.write_text(full_html_uk, encoding="utf-8")
    return InteractiveReport(
        title_en,
        sections_en,
        full_html_en,
        output_path,
        {"en": full_html_en, "uk": full_html_uk},
        {"en": output_path, "uk": output_path_uk},
    )
