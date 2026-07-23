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

1. Select the model folder containing SAMPLES.
2. Press Save.
3. Open Training and unlock protected settings when necessary.
4. Select Training Mode, architecture, image size and Split Mode.
5. Start with ValidSplit 0.1 and TestSplit 0.1.
6. Press Start Trainer.
7. Check Model Quality, Charts and Analysis Reports after training.

Recommended new-project values:
• Training Mode: normal
• Epochs: 20
• BatchSize: 32
• ImgDim: 100
• Colour: RGB
• Architecture: BalancedCNN
• Split Mode: group when related frames or batches exist
• ValidSplit: 0.1
• TestSplit: 0.1""",
            ),
            (
                "Visible Settings",
                """VISIBLE TRAINING SETTINGS

Training Mode
• quick — fastest diagnostic experiment;
• normal — recommended automatic balance;
• accurate — slower final run with more patience.

Epochs — maximum dataset passes. Automatic early stopping may finish sooner.
Increase in steps of 10. More epochs do not repair incorrect data.

BatchSize — images per optimizer step. Start at 32. After a memory error use
16, then 8. Larger batches are not automatically more accurate.

ImgDim — square input image size. Start at 100. Change in steps of 16 or 32.
Increase it when the smallest important defect becomes only 1–2 pixels.

Colour — RGB when colour matters; GRAY when only shape or texture matters.

ChooseModeMl
• FastCNN — data-flow and short experiments;
• BalancedCNN — recommended for most datasets;
• ComplexCNN — large clean datasets with difficult class boundaries.

Learning rate, dropout, L2, weight decay, class weights, seed, callbacks,
export and memory limits are selected automatically by Training Mode.""",
            ),
            (
                "Automatic Profiles",
                """AUTOMATIC PROFILE VALUES

QUICK
Learning rate 0.001; weight decay 0.00001; dropout 0.05/0.10/0.20;
L2 0.00001; Reduce LR after 3 stagnant epochs; stop after 8;
maximum effective batch 64.

NORMAL — RECOMMENDED
Learning rate 0.0005; weight decay 0.0001; dropout 0.10/0.20/0.30;
L2 0.0001; Reduce LR after 5 stagnant epochs; stop after 12;
maximum effective batch 64.

ACCURATE
Learning rate 0.0003; weight decay 0.0001; dropout 0.10/0.15/0.25;
L2 0.0001; Reduce LR after 7 stagnant epochs; stop after 18;
maximum effective batch 32.

All profiles monitor val_loss, halve the learning rate on a plateau, save only
the best checkpoint, restore the best weights and use seed 42 by default.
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

With ValidSplit 0.1 and TestSplit 0.1:
• approximately 80% is train;
• 10% is validation;
• 10% is independent test.

For 1,000 independent samples this is approximately 800 / 100 / 100.
ValidSplit + TestSplit must be below 1. On a small dataset, add independent
samples instead of reducing validation and test almost to zero.""",
            ),
            (
                "Split Mode",
                """SPLIT MODE

GROUP — recommended when related images exist.
Every file with the same group ID remains entirely in train, validation or
test. Use it for repeated frames, several views/crops of one granule, capture
series or production batches. It prevents nearly identical objects leaking
between train and validation/test.

A flat dataset runs without renaming: each existing file becomes an in-memory
group. However, if several unrelated file names show the same physical object
and contain no grouping signal, software cannot reliably guess that relation.
True group protection then needs a shared series, batch, folder or other ID.

STRATIFIED RANDOM
Randomly splits independent images while approximately preserving every class
proportion. Use only when every file represents an independent physical object.
Do not use it for repeated frames, augmented copies or crops of one source.""",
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
                "Troubleshooting",
                """TROUBLESHOOTING

Training does not start:
• SAMPLES must contain at least two non-empty class folders;
• every class needs enough images or independent groups for three-way split;
• ValidSplit + TestSplit must be below 1;
• inspect Console for the exact exception.

Out of GPU memory:
1. BatchSize 32 → 16 → 8.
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

1. Виберіть папку моделі, у якій є SAMPLES.
2. Натисніть Save.
3. Відкрийте Training і за потреби розблокуйте захищені налаштування.
4. Виберіть Training Mode, архітектуру, ImgDim і Split Mode.
5. Для початку залиште ValidSplit 0.1 і TestSplit 0.1.
6. Натисніть Start Trainer.
7. Після навчання перевірте Model Quality, Charts і Analysis Reports.

Рекомендовані значення нового проєкту:
• Training Mode: normal
• Epochs: 20
• BatchSize: 32
• ImgDim: 100
• Colour: RGB
• Архітектура: BalancedCNN
• Split Mode: group, якщо є пов’язані кадри або партії
• ValidSplit: 0.1
• TestSplit: 0.1""",
            ),
            (
                "Видимі параметри",
                """ВИДИМІ ПАРАМЕТРИ НАВЧАННЯ

Training Mode
• quick — найшвидший діагностичний експеримент;
• normal — рекомендований автоматичний баланс;
• accurate — повільніший фінальний запуск із більшим терпінням.

Epochs — максимальна кількість проходів. Early stopping може завершити раніше.
Збільшуйте кроком 10. Більша кількість епох не виправить неправильні дані.

BatchSize — картинок за крок optimizer. Починайте з 32. При помилці пам’яті
використовуйте 16, потім 8. Більший batch не означає кращу точність.

ImgDim — квадратний розмір входу. Починайте зі 100. Змінюйте кроком 16 або 32.
Збільшуйте, якщо найменший важливий дефект став шириною лише 1–2 пікселі.

Colour — RGB, якщо важливий колір; GRAY, якщо важлива форма або текстура.

ChooseModeMl
• FastCNN — перевірка даних і короткі експерименти;
• BalancedCNN — рекомендовано для більшості датасетів;
• ComplexCNN — великий чистий датасет зі складними межами класів.

Learning rate, dropout, L2, weight decay, ваги класів, seed, callbacks,
export і обмеження пам’яті автоматично вибирає Training Mode.""",
            ),
            (
                "Автоматичні профілі",
                """ТОЧНІ ЗНАЧЕННЯ АВТОМАТИЧНИХ ПРОФІЛІВ

QUICK
Learning rate 0.001; weight decay 0.00001; dropout 0.05/0.10/0.20;
L2 0.00001; Reduce LR після 3 епох без покращення; зупинка після 8;
максимальний фактичний batch 64.

NORMAL — РЕКОМЕНДОВАНО
Learning rate 0.0005; weight decay 0.0001; dropout 0.10/0.20/0.30;
L2 0.0001; Reduce LR після 5 епох без покращення; зупинка після 12;
максимальний фактичний batch 64.

ACCURATE
Learning rate 0.0003; weight decay 0.0001; dropout 0.10/0.15/0.25;
L2 0.0001; Reduce LR після 7 епох без покращення; зупинка після 18;
максимальний фактичний batch 32.

Усі профілі контролюють val_loss, ділять learning rate на 2 на плато,
зберігають лише найкращий checkpoint, повертають найкращі ваги й за
замовчуванням використовують seed 42. Ваги класів рахуються тільки з train.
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

При ValidSplit 0.1 і TestSplit 0.1:
• приблизно 80% — train;
• 10% — validation;
• 10% — незалежний test.

Для 1 000 незалежних зразків це приблизно 800 / 100 / 100.
ValidSplit + TestSplit має бути менше 1. Для малого датасету краще додати
незалежні зразки, а не зменшувати validation і test майже до нуля.""",
            ),
            (
                "Split Mode",
                """SPLIT MODE

GROUP — рекомендовано, коли є пов’язані картинки.
Усі файли з однаковим group ID повністю залишаються лише в train, validation
або test. Використовуйте для повторних кадрів, кількох ракурсів/вирізок однієї
гранули, серій зйомки або виробничих партій. Це не дозволяє майже однаковим
об’єктам потрапити одночасно в train і validation/test.

Плоский датасет працює без перейменування: кожен файл стає внутрішньою групою.
Але якщо файли з різними непов’язаними назвами показують один фізичний об’єкт
і не мають ознаки групи, програма не може надійно вгадати цей зв’язок.
Для справжнього group-захисту потрібна серія, партія, папка або інший ID.

STRATIFIED RANDOM
Випадково ділить незалежні картинки зі збереженням приблизної частки класів.
Використовуйте лише коли кожен файл — окремий фізичний об’єкт. Не використовуйте
для повторних кадрів, augmentation-копій або вирізок одного джерела.""",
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
                "Діагностика",
                """ДІАГНОСТИКА

Навчання не запускається:
• SAMPLES має містити мінімум дві непорожні папки класів;
• кожен клас повинен мати достатньо картинок або незалежних group;
• ValidSplit + TestSplit має бути менше 1;
• точну помилку дивіться в Console.

Не вистачає GPU-пам’яті:
1. BatchSize 32 → 16 → 8.
2. Зменшіть ImgDim на 16 або 32.
3. Використайте BalancedCNN або FastCNN.
4. Звільніть попередню модель або перезапустіть trainer.

Train покращується, validation погіршується:
• перевірте labels і дублікати;
• додайте справді різні об’єкти та виробничі партії;
• не збільшуйте лише Epochs;
• перевірте group для пов’язаних кадрів.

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
