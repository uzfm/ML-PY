"""Bilingual Qt Help content.

This module is intentionally imported only when the operator presses Help.
Keeping the text here prevents the application window code from being filled
with documentation and makes the guide independently maintainable.
"""

from __future__ import annotations


def get_help_sections() -> dict[str, list[tuple[str, str]]]:
    return {
        "English": [
            (
                "Quick Start",
                """QUICK START

1. Press Select Models Path and choose the parent folder containing model subfolders.
2. Select the required model by its folder name in the Model list, then press Save.
3. Open Training and unlock protected settings when necessary.
4. Select Training Mode, architecture, image size and Split Mode.
5. Start with Validation/Test split 0.1; TestSplit follows it automatically.
6. Press Start Trainer.
7. Check Model Quality, Charts and Analysis Reports after training.

Recommended new-project values:
• Training Mode: normal
• Epochs: 20
• BatchSize: 250
• ImgDim: 100
• Colour: RGB
• Architecture: BalancedCNN
• Split Mode: stratified_random for the main SAMPLES dataset
• Validation/Test split: 0.1 (10% validation and 10% test)
• external_paths: enable only the external validation/test datasets you have

Analysis image reclassification:
• click one image to select it;
• hold Ctrl and click to select individual images;
• hold Shift to select a continuous range;
• drag a selection rectangle across several images;
• choose Target class and press Move to Class.
The operation never overwrites existing files, and nested batch/group folders
are preserved. Press Refresh manually when you want to update class counts.
Open Folder opens the folder currently selected for Analysis.""",
            ),
            (
                "Visible Settings",
                """VISIBLE TRAINING SETTINGS

Training Mode
• quick — fastest diagnostic experiment;
• normal — recommended automatic balance;
• accurate — slower final run with more patience.

Initialization
• From Scratch — create or continue independent weights for the selected architecture;
• Pretrained + Fine-tuning — warm up the classifier head on ImageNet weights,
  then unfreeze the backbone with a lower learning rate.
This pretrained mode is available only for EfficientNet-B0 because the other
listed models use custom architectures without compatible official weights.

Epochs — exact maximum dataset passes. If Epochs is 200, training runs all
200 epochs unless Stop Training is pressed or a critical error/NaN occurs.
Increase in steps of 10. More epochs do not repair incorrect data.

BatchSize — select the exact images per optimizer step from the fixed list
250, 500, 750, ..., 4000 (step 250).
The selected value is never changed implicitly. Start at 250. If a larger value
does not fit in memory, select the next lower value from the list.

ImgDim — select the exact square input size: 32, 64, 100, 160, 200 or 256.
Increase it when the smallest important defect becomes only 1–2 pixels.

Colour — RGB when colour matters; GRAY when only shape or texture matters.

ChooseModeMl
• FastCNN — data-flow and short experiments;
• BalancedCNN — recommended for most datasets;
• ComplexCNN — large clean datasets with difficult class boundaries;
• MobileNetV4 — the standard MobileNetV4-Conv-Small mobile architecture;
• ConvNeXt-Atto — a very compact modern ConvNeXt;
• EfficientNet-B0 — the standard EfficientNet baseline;
• ResNet18 — the classic 18-layer residual network.

All four standard architectures require ImgDim 32 or greater. Pretrained
EfficientNet-B0 weights are downloaded only when that initialization is selected.

Each architecture has one named model in keras_models. Initialization is used
only when that architecture has no saved model yet. An existing compatible
model always continues from its saved weights regardless of this field.
The runtime ONNX artifact remains a single stable model.onnx. Use Export
Selected to ONNX to replace it from saved Keras weights without retraining.

Learning rate, dropout, L2, weight decay, class weights, seed, callbacks,
export and memory limits are selected automatically by Training Mode.""",
            ),
            (
                "Standard Architectures",
                """STANDARD ARCHITECTURES: DIFFERENCES AND RATINGS

The ratings below compare the architectures, not the trained model. Actual
quality must be read from the independent Test report after training all
candidates on exactly the same split manifest and seed.

MobileNetV4 (Conv-Small)
• Speed design: 5/5. Quality potential: 4/5. Parameters: about 2.52 M.
• Uses Universal Inverted Bottlenecks and depthwise convolutions.
• Best first choice for CPU/mobile/embedded inference and small model files.
• Trade-off: the smallest capacity of the four; depthwise layers are not
  always fastest on a desktop GPU.

ConvNeXt-Atto
• Speed design: 3/5. Quality potential: 4/5. Parameters: about 3.38 M.
• Modern pure convolutional blocks: 7x7 depthwise convolution, LayerNorm,
  GELU and channel expansion.
• Good compact balance for subtle texture and shape differences.
• Trade-off: usually slower than MobileNetV4 and more sensitive to having
  enough varied training data.

EfficientNet-B0
• Speed design: 4/5. Quality potential: 5/5. Parameters: about 4.05 M.
• Strong, widely used baseline with balanced depth, width and resolution.
• Recommended when quality is more important than minimum latency.
• Trade-off: slowest of these four in the local RTX 3080 reference test.

ResNet18
• Speed design: 2/5. Quality potential: 3/5. Parameters: about 11.19 M.
• Classic residual blocks; simple, stable and easy to optimize.
• Strong diagnostic baseline and often very fast on a desktop GPU.
• Trade-off: largest model and more memory traffic; less attractive for
  mobile deployment despite excellent GPU execution.

LOCAL SPEED REFERENCE — RTX 3080, ImgDim 100, RGB, batch 32
Inference, lower is better:
1. ResNet18 — 0.52 ms/image
2. MobileNetV4 — 0.87 ms/image
3. ConvNeXt-Atto — 1.18 ms/image
4. EfficientNet-B0 — 1.81 ms/image

These numbers are only a reproducible reference for this workstation. CPU,
ONNX Runtime, another GPU and batch 1 can change the order. For a fair quality
comparison, keep dataset, split_manifest.json, seed, ImgDim and Training Mode
identical, then compare Test balanced accuracy and per-class recall.""",
            ),
            (
                "Automatic Profiles",
                """AUTOMATIC PROFILE VALUES

QUICK
Learning rate 0.001; weight decay 0.00001; dropout 0.05/0.10/0.20;
L2 0.00001; Reduce LR after 3 stagnant epochs;
the selected BatchSize; the profile does not cap it.

NORMAL — RECOMMENDED
Learning rate 0.0005; weight decay 0.0001; dropout 0.10/0.20/0.30;
L2 0.0001; Reduce LR after 5 stagnant epochs;
the selected BatchSize; the profile does not cap it.

ACCURATE
Learning rate 0.0003; weight decay 0.0001; dropout 0.10/0.15/0.25;
L2 0.0001; Reduce LR after 7 stagnant epochs;
the selected BatchSize; the profile does not cap it.

All profiles monitor val_loss, halve the learning rate on a plateau, save only
the best checkpoint and use seed 42 by default. They do not stop training early.
Stop Training finishes the current epoch and then saves/exports the best fully
validated epoch. A critical error or NaN still stops training for safety.
Class weights are calculated from train only. Validation and test never set
class weights or update model parameters.""",
            ),
            (
                "Train / Validation / Test",
                """WHY THREE DATA PARTS ARE REQUIRED

Train updates model weights.
Validation never updates weights. It selects the best epoch, reduces learning
rate and detects overfitting.
Test is an untouched final examination after training. It must not select the
best epoch or be repeatedly used for tuning.

With Validation/Test split 0.1:
• approximately 80% is train;
• 10% is validation;
• 10% is independent test.

For 1,000 independent samples this is approximately 800 / 100 / 100.
The test percentage is automatic and always equals the validation percentage.
Both percentages together must remain below 1. On a small dataset, add
independent samples instead of reducing validation and test almost to zero.""",
            ),
            (
                "Split Mode",
                """SPLIT MODE

STRATIFIED RANDOM
Uses the selected model folder's SAMPLES directory and randomly creates train,
validation and test while approximately preserving every class proportion.
If no external checkbox is selected, this is also the fallback behaviour of
external_paths.

EXTERNAL PATHS
Enables separate checkboxes and folders for validation and test. A path is used
only while its checkbox is enabled. If both external paths are enabled, every
main SAMPLES image is used for training. If only one external path is enabled,
the other holdout is created from main SAMPLES.

Use one path for validation and test makes both checkboxes active and splits
that external dataset randomly 50/50. Selecting the identical folder in both
fields has the same result. External folders must contain exactly the same
class names as the main SAMPLES dataset. They may be selected directly or as a
parent folder containing SAMPLES.""",
            ),
            (
                "Model Quality",
                """MODEL QUALITY

Model Quality = 80% balanced independent-test accuracy
              + 20% independent-test embedding separation.

Balanced accuracy gives every class equal importance even when class sizes
differ. Embedding separation checks whether independent test classes form
distinct feature clusters.

Excellent: 85% or higher.
Good: 70–84.9%.
Needs improvement: 55–69.9%.
Poor: below 55%.

Train accuracy and validation accuracy show training progress. They are not
final production quality and can be misleading when related frames leak
between data parts.""",
            ),
            (
                "Charts and Reports",
                """CHARTS AND ANALYSIS REPORTS

Loss should normally decrease. If train loss falls while val_loss rises, the
model is overfitting.

Accuracy compares train and validation classification accuracy. A persistent
large gap indicates weak generalization.

Independent reports include confusion matrices, per-class precision, recall
and F1, real-versus-predicted counts, confidence, class counts, embedding
distribution, similarity and intra/inter-class distances.

Always inspect per-class recall. High overall accuracy can hide a class that is
almost never detected. Refresh Reports after training.""",
            ),
            (
                "Automatic Self-Training",
                """AUTOMATIC SELF-TRAINING

Auto Training is a repeatable relabel-and-train scenario. It is available
without the Training Access password. This is deliberate: the scenario has
clear limits, a visible progress status, a Stop button and a per-cycle table.
It still changes dataset folders and trains a model, so make a backup of
SAMPLES before using it on production data.

WHAT HAPPENS IN ONE CYCLE
1. The program analyzes every current class folder one after another with the
   active model.
2. It compares the predicted class and confidence with the configured
   Confidence threshold.
3. Only an image at or above the threshold whose predicted class differs from
   its current folder is moved. An image predicted as its existing class is
   counted as Already correct and is never copied, renamed or moved.
4. Images below the threshold remain where they are. They are counted as
   Below threshold; this is not an error and does not mean they were moved.
5. The model trains for exactly Epochs per cycle, then validation accuracy is
   read and the next cycle starts only if no stop rule has been reached.

FIELDS
• Confidence threshold: minimum prediction confidence required for a physical
  move. Start at 95%. Lower values move more images but increase the risk of
  reinforcing a wrong label.
• Epochs per cycle: exact number of epochs for each training stage. This value
  is also written to the normal Epochs field before the scenario starts.
• Maximum cycles: hard upper limit for analyze → move → train repetitions.
• Target validation accuracy: stop after a cycle reaches this validation value.
  It is a training control, not final proof of model quality.
• Minimum moved images: stop after relabeling when fewer images qualified.
  Use 1 to stop when no folder change was needed; use 0 to train even when all
  high-confidence predictions were already correct.
• Stop after stagnant cycles: stop when validation accuracy does not improve
  over this many completed cycles.

STATUS, TABLE AND BUTTONS
The large dark-yellow message beside Stop Scenario shows the current cycle,
stage, epoch progress and estimated remaining time. The table is aggregate
statistics only: Moved, Already correct and Below threshold are counts, not a
list of individual pictures. Green results qualified for a move; red results
remained below the threshold. Start Scenario begins at cycle 1. Stop Scenario
requests a safe stop; the current backend operation is allowed to finish its
current safe step before the scenario ends.

VALIDATION AND TEST
Validation images guide training decisions, including the target and stagnant
rules. Test images must remain independent and are not used to decide when to
stop or which scenario is best. After the scenario finishes, use Charts,
Reports and the independent test split to judge real quality. For the strongest
check, keep validation/test in separate external_paths folders that contain no
copies of main SAMPLES images.

RECOMMENDED FIRST RUN
Back up SAMPLES, use Confidence threshold 95%, Epochs per cycle 5, Maximum
cycles 2–3, Minimum moved images 1 and inspect Charts/Reports after finishing.
If a class is weak, add genuinely new, correctly labelled images rather than
reducing the threshold aggressively. Auto Training is not a substitute for
label audit, balanced class coverage or an independent test set.""",
            ),
            (
                "Troubleshooting",
                """TROUBLESHOOTING

Training does not start:
• SAMPLES must contain at least two non-empty class folders;
• every class needs enough images for every active data part;
• Validation/Test split must be below 0.5;
• enabled external paths must exist and contain exactly the training classes;
• inspect Console for the exact exception.

Out of GPU memory:
1. Reduce BatchSize by one available step at a time, down to 250.
2. Reduce ImgDim by 16 or 32.
3. Use BalancedCNN or FastCNN.
4. Release the previous model or restart the trainer.

Train improves but validation worsens:
• audit labels and duplicates;
• add genuinely different objects and production batches;
• do not merely increase Epochs;
• verify that related frames are grouped.

Validation is excellent but test is poor:
• inspect dataset origin and leakage;
• collect a new untouched test set;
• verify that production variability is represented.""",
            ),
            (
                "Contacts",
                """Microptik BV
Rijksweg 14a, 4511PJ Breskens, The Netherlands
T +31653355677
sales@microptik.eu

Software developer: Cherekh Yurii
Phone: +380931041315
Messengers: Viber, Telegram, WhatsApp, Signal""",
            ),
        ],
        "Українська": [
            (
                "Швидкий старт",
                """ШВИДКИЙ СТАРТ

1. Натисніть Select Models Path і виберіть батьківську папку з підпапками моделей.
2. Виберіть потрібну модель за назвою її папки у списку Model і натисніть Save.
3. Відкрийте Training і за потреби розблокуйте захищені налаштування.
4. Виберіть Training Mode, архітектуру, ImgDim і Split Mode.
5. Для початку залиште Validation/Test split 0.1; TestSplit змінюється автоматично.
6. Натисніть Start Trainer.
7. Після навчання перевірте Model Quality, Charts і Analysis Reports.

Рекомендовані значення нового проєкту:
• Training Mode: normal
• Epochs: 20
• BatchSize: 250
• ImgDim: 100
• Colour: RGB
• Архітектура: BalancedCNN
• Split Mode: stratified_random для основного SAMPLES
• Validation/Test split: 0.1 (10% validation і 10% test)
• external_paths: вмикайте лише наявні зовнішні validation/test набори

Перенесення зразків між класами у вкладці Analysis:
• один клік вибирає одне зображення;
• Ctrl + клік вибирає окремі зображення;
• Shift вибирає неперервний діапазон;
• рамка мишею вибирає одразу кілька зображень;
• виберіть Target class і натисніть Move to Class.
Наявні файли ніколи не перезаписуються, а вкладені папки партій/груп
зберігаються. Для оновлення лічильників класів натисніть Refresh вручну.
Open Folder відкриває папку, вибрану для Analysis.""",
            ),
            (
                "Видимі параметри",
                """ВИДИМІ ПАРАМЕТРИ НАВЧАННЯ

Training Mode
• quick — найшвидший діагностичний експеримент;
• normal — рекомендований автоматичний баланс;
• accurate — повільніший фінальний запуск із більшим терпінням.

Initialization
• From Scratch — створює або продовжує окремі ваги вибраної архітектури;
• Pretrained + Fine-tuning — спочатку навчає classifier head на вагах ImageNet,
  потім розморожує backbone зі зменшеним learning rate.
Цей pretrained-режим доступний лише для EfficientNet-B0, бо інші моделі у
списку мають власні архітектури без сумісних офіційних готових ваг.

Epochs — точна максимальна кількість проходів. Якщо задано 200, виконуються
всі 200, окрім натискання Stop Training або
критичної помилки/NaN. Збільшуйте кроком 10. Більша кількість епох не
виправить неправильні дані.

BatchSize — виберіть точну кількість картинок за крок optimizer із фіксованого
списку 250, 500, 750, ..., 4000 (крок 250).
Вибране значення ніколи не змінюється приховано. Починайте з 250. Якщо більше
значення не вміщується у пам’ять, виберіть наступне менше зі списку.

ImgDim — виберіть точний квадратний розмір входу: 32, 64, 100, 160, 200 або 256.
Збільшуйте, якщо найменший важливий дефект став шириною лише 1–2 пікселі.

Colour — RGB, якщо важливий колір; GRAY, якщо важлива форма або текстура.

ChooseModeMl
• FastCNN — перевірка даних і короткі експерименти;
• BalancedCNN — рекомендовано для більшості датасетів;
• ComplexCNN — великий чистий датасет зі складними межами класів;
• MobileNetV4 — стандартна мобільна MobileNetV4-Conv-Small;
• ConvNeXt-Atto — дуже компактна сучасна ConvNeXt;
• EfficientNet-B0 — стандартний baseline EfficientNet;
• ResNet18 — класична 18-шарова residual-мережа.

Усі чотири стандартні архітектури потребують ImgDim не менше 32. Ваги
EfficientNet-B0 завантажуються лише після явного вибору pretrained-режиму.

Кожна архітектура має одну іменовану модель у keras_models. Initialization
діє лише тоді, коли збереженої моделі цієї архітектури ще немає. Сумісна
наявна модель завжди продовжує навчання зі своїх ваг. Для виконання лишається
один стабільний model.onnx. Кнопка
Export Selected to ONNX замінює його з готової Keras-моделі без навчання.

Learning rate, dropout, L2, weight decay, ваги класів, seed, callbacks,
export і обмеження пам’яті автоматично вибирає Training Mode.""",
            ),
            (
                "Стандартні архітектури",
                """СТАНДАРТНІ АРХІТЕКТУРИ: ВІДМІННОСТІ ТА РЕЙТИНГ

Наведений рейтинг порівнює можливості архітектур, а не вже навчені моделі.
Реальну якість показує лише незалежний Test після навчання всіх кандидатів
на однаковому split manifest і з однаковим seed.

MobileNetV4 (Conv-Small)
• Проєктна швидкість: 5/5. Потенціал якості: 4/5. Приблизно 2,52 млн параметрів.
• Universal Inverted Bottleneck і depthwise-згортки.
• Найкращий перший вибір для CPU, mobile/embedded і малого файла моделі.
• Компроміс: найменша місткість; на desktop GPU depthwise-шари не завжди
  найшвидші.

ConvNeXt-Atto
• Проєктна швидкість: 3/5. Потенціал якості: 4/5. Приблизно 3,38 млн параметрів.
• Сучасна чиста CNN: depthwise 7x7, LayerNorm, GELU та розширення каналів.
• Добрий компактний баланс для тонких відмінностей текстури й форми.
• Компроміс: зазвичай повільніша за MobileNetV4 і потребує достатньо
  різноманітних навчальних даних.

EfficientNet-B0
• Проєктна швидкість: 4/5. Потенціал якості: 5/5. Приблизно 4,05 млн параметрів.
• Сильний перевірений baseline зі збалансованою глибиною, шириною й роздільністю.
• Рекомендовано, коли якість важливіша за мінімальну затримку.
• Компроміс: найповільніша з чотирьох у локальному тесті RTX 3080.

ResNet18
• Проєктна швидкість: 2/5. Потенціал якості: 3/5. Приблизно 11,19 млн параметрів.
• Класичні residual-блоки; проста, стабільна та добре оптимізується.
• Сильний контрольний baseline і часто дуже швидка на desktop GPU.
• Компроміс: найбільша модель і більше звернень до пам’яті; для mobile
  менш приваблива, навіть якщо на GPU працює чудово.

ЛОКАЛЬНИЙ ТЕСТ ШВИДКОСТІ — RTX 3080, ImgDim 100, RGB, batch 32
Inference, менше — краще:
1. ResNet18 — 0,52 мс/картинку
2. MobileNetV4 — 0,87 мс/картинку
3. ConvNeXt-Atto — 1,18 мс/картинку
4. EfficientNet-B0 — 1,81 мс/картинку

Ці числа — контрольний тест саме цього ПК. CPU, ONNX Runtime, інша GPU або
batch 1 можуть змінити порядок. Для чесного порівняння якості не змінюйте
датасет, split_manifest.json, seed, ImgDim і Training Mode; порівнюйте Test
balanced accuracy та recall кожного класу.""",
            ),
            (
                "Автоматичні профілі",
                """ТОЧНІ ЗНАЧЕННЯ АВТОМАТИЧНИХ ПРОФІЛІВ

QUICK
Learning rate 0.001; weight decay 0.00001; dropout 0.05/0.10/0.20;
L2 0.00001; Reduce LR після 3 епох без покращення;
максимальний фактичний batch 64.

NORMAL — РЕКОМЕНДОВАНО
Learning rate 0.0005; weight decay 0.0001; dropout 0.10/0.20/0.30;
L2 0.0001; Reduce LR після 5 епох без покращення;
максимальний фактичний batch 64.

ACCURATE
Learning rate 0.0003; weight decay 0.0001; dropout 0.10/0.15/0.25;
L2 0.0001; Reduce LR після 7 епох без покращення;
максимальний фактичний batch 32.

Усі профілі контролюють val_loss, ділять learning rate на 2 на плато,
зберігають лише найкращий checkpoint і за замовчуванням використовують seed 42.
Автоматичної ранньої зупинки немає. Stop Training завершує поточну епоху,
після чого зберігає та експортує найкращу повністю перевірену епоху.
Критична помилка або NaN усе одно зупиняє навчання для безпеки.
Ваги класів рахуються тільки з train.
Validation і test не задають ваги класів і не змінюють параметри моделі.""",
            ),
            (
                "Train / Validation / Test",
                """НАВІЩО ПОТРІБНІ ТРИ ЧАСТИНИ ДАНИХ

Train змінює ваги моделі.
Validation не змінює ваги. Вона вибирає найкращу епоху, зменшує learning rate
і показує перенавчання.
Test — недоторканий фінальний іспит після навчання. Він не має вибирати
найкращу епоху або постійно використовуватися для підбору параметрів.

При Validation/Test split 0.1:
• приблизно 80% — train;
• 10% — validation;
• 10% — незалежний test.

Для 1 000 незалежних зразків це приблизно 800 / 100 / 100.
TestSplit автоматично дорівнює validation-відсотку. Сума обох часток має бути
менше 1. Для малого датасету краще додати незалежні зразки, а не зменшувати
validation і test майже до нуля.""",
            ),
            (
                "Split Mode",
                """SPLIT MODE

STRATIFIED RANDOM
Бере SAMPLES вибраної моделі та випадково створює train, validation і test,
приблизно зберігаючи частку кожного класу. Якщо в external_paths не вибрано
жодного чекбокса, програма також використовує цей стандартний поділ.

EXTERNAL PATHS
Активує окремі чекбокси й шляхи validation та test. Шлях використовується лише
коли його чекбокс увімкнений. Якщо активні обидва зовнішні шляхи, всі картинки
основного SAMPLES використовуються для train. Якщо активний лише один шлях,
другий holdout формується з основного SAMPLES.

Use one path for validation and test вмикає обидва набори та випадково ділить
зовнішній каталог 50/50. Однакові шляхи у двох полях дають той самий результат.
Зовнішні каталоги повинні мати точно ті самі назви класів, що й основний
SAMPLES. Можна вибрати сам каталог із класами або його батьківський каталог,
всередині якого є SAMPLES.""",
            ),
            (
                "Model Quality",
                """MODEL QUALITY

Model Quality = 80% balanced accuracy незалежного test
              + 20% розділення embedding незалежного test.

Balanced accuracy дає кожному класу однакову вагу навіть при різній кількості
зразків. Embedding separation перевіряє, чи незалежні test-класи утворюють
окремі кластери ознак.

Excellent: 85% і вище.
Good: 70–84.9%.
Needs improvement: 55–69.9%.
Poor: нижче 55%.

Train accuracy і validation accuracy показують хід навчання, але не фінальну
виробничу якість. При leakage пов’язаних кадрів вони можуть вводити в оману.""",
            ),
            (
                "Графіки та звіти",
                """ГРАФІКИ ТА ANALYSIS REPORTS

Loss зазвичай має зменшуватися. Якщо train loss падає, а val_loss росте,
модель перенавчається.

Accuracy порівнює train і validation. Великий стабільний розрив означає слабке
узагальнення.

Незалежні звіти містять confusion matrices, precision/recall/F1 кожного класу,
реальні проти передбачених класів, confidence, class counts, embedding
distribution, similarity та intra/inter-class distances.

Завжди перевіряйте recall кожного класу. Висока загальна accuracy може
приховувати клас, який майже ніколи не визначається. Після навчання натисніть
Refresh Reports.""",
            ),
            (
                "Автоматичне навчання",
                """АВТОМАТИЧНЕ НАВЧАННЯ

Auto Training — це повторюваний сценарій «пересортувати й навчити». Він
доступний без пароля Training Access. Це навмисно: сценарій має зрозумілі
межі, видимий статус, кнопку Stop і таблицю кожного циклу. Проте він змінює
папки датасету та навчає модель, тому перед запуском на робочих даних зробіть
резервну копію SAMPLES.

ЩО ВІДБУВАЄТЬСЯ В ОДНОМУ ЦИКЛІ
1. Програма по черзі аналізує активною моделлю кожну наявну папку класу.
2. Порівнює передбачений клас і confidence із заданим Confidence threshold.
3. Переміщується лише картинка з confidence не нижче порога, якщо її
   передбачений клас відрізняється від поточної папки. Якщо модель передбачила
   поточний клас, картинка рахується як Already correct і не копіюється,
   не перейменовується та не переміщується.
4. Картинки нижче порога залишаються у своїй папці. Це лічильник Below
   threshold, а не помилка і не факт переміщення.
5. Модель навчається рівно Epochs per cycle епох, зчитується validation
   accuracy, і наступний цикл починається лише якщо не спрацювала умова зупинки.

ПОЛЯ
• Confidence threshold: мінімальна впевненість для фізичного перенесення.
  Починайте з 95%. Менший поріг перемістить більше картинок, але підвищує ризик
  закріпити помилкову мітку.
• Epochs per cycle: точна кількість епох кожного навчального етапу. Перед
  стартом вона також записується у звичайне поле Epochs.
• Maximum cycles: жорстка верхня межа повторів «аналіз → перенос → навчання».
• Target validation accuracy: зупинка після циклу, який досяг цього validation
  значення. Це керування навчанням, а не фінальний доказ якості моделі.
• Minimum moved images: зупинка після пересортування, якщо пройшло поріг менше
  картинок. Значення 1 зупиняє сценарій, коли змін папок не було; 0 дозволяє
  навчання, навіть якщо всі високовпевнені передбачення вже правильні.
• Stop after stagnant cycles: зупинка, коли validation accuracy не покращується
  впродовж заданої кількості завершених циклів.

СТАТУС, ТАБЛИЦЯ Й КНОПКИ
Велике темно-жовте повідомлення біля Stop Scenario показує цикл, етап, хід
епохи та орієнтовний час. У таблиці лише загальна статистика: Moved, Already
correct і Below threshold — це кількості, а не перелік усіх картинок. Зелені
результати пройшли поріг для перенесення; червоні залишилися нижче порога.
Start Scenario запускає з циклу 1. Stop Scenario запитує безпечну зупинку:
поточна операція завершує свій безпечний крок і після цього сценарій завершується.

VALIDATION І TEST
Validation-картинки керують рішеннями навчання, зокрема target і stagnant
rules. Test-картинки повинні бути незалежними: вони не використовуються для
зупинки або вибору найкращого сценарію. Після завершення оцінюйте реальну
якість через Charts, Reports та незалежний test split. Для найсильнішої
перевірки тримайте validation/test в окремих external_paths каталогах без
копій картинок з основного SAMPLES.

РЕКОМЕНДОВАНИЙ ПЕРШИЙ ЗАПУСК
Зробіть backup SAMPLES, встановіть Confidence threshold 95%, Epochs per cycle
5, Maximum cycles 2–3, Minimum moved images 1 і після завершення перевірте
Charts/Reports. Якщо клас слабкий, додайте справді нові правильно розмічені
картинки, а не знижуйте поріг різко. Auto Training не замінює аудит міток,
збалансовані класи та незалежний test set.""",
            ),
            (
                "Діагностика",
                """ДІАГНОСТИКА

Навчання не запускається:
• SAMPLES має містити мінімум дві непорожні папки класів;
• кожен клас повинен мати достатньо картинок для всіх активних частин;
• Validation/Test split має бути менше 0.5;
• зовнішні набори повинні мати ті самі класи, що й train;
• точну помилку дивіться в Console.

Не вистачає GPU-пам’яті:
1. Зменшуйте BatchSize на один доступний крок за раз, мінімум до 250.
2. Зменшіть ImgDim на 16 або 32.
3. Використайте BalancedCNN або FastCNN.
4. Звільніть попередню модель або перезапустіть trainer.

Train покращується, validation погіршується:
• перевірте labels і дублікати;
• додайте справді різні об’єкти та виробничі партії;
• не збільшуйте лише Epochs;
• перевірте, що validation не містить копій train-зображень.

Validation чудова, test слабкий:
• перевірте походження датасету та leakage;
• зберіть новий недоторканий test;
• перевірте виробничу варіативність.""",
            ),
            (
                "Контакти",
                """Microptik BV
Rijksweg 14a, 4511PJ Breskens, The Netherlands
T +31653355677
sales@microptik.eu

Розробник програмного забезпечення: Cherekh Yurii
Телефон: +380931041315
Месенджери: Viber, Telegram, WhatsApp, Signal""",
            ),
        ],
    }
