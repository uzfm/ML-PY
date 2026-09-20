# ML Trainer Qt

Нативна версія інтерфейсу без HTML і без HTTP-сервера.

Запуск:

```powershell
python -m pip install -r QT\requirements.txt
python QT\main.py
```

Або подвійним кліком по `QT\run.bat`.

## Збірка EXE та встановлення ярликів

Запусти подвійним кліком:

```text
QT\BUILD_AND_INSTALL.bat
```

Скрипт встановить залежності збірки, створить
`QT\dist\ML_MicrOptik\ML_MicrOptik.exe` і додасть ярлики з іконкою
`AI.ico` на робочий стіл та в меню «Пуск». Створюються рівно два ярлики:
«ML MicrOptik» для запуску програми та «ML MicrOptik Installer» для
встановлення, оновлення або видалення.

Для перенесення на комп'ютер без Python потрібно копіювати всю папку
`QT\dist\ML_MicrOptik`, а не один EXE. На іншому комп'ютері запусти з цієї
папки `INSTALL_ON_THIS_PC.cmd`. Він не використовує Python: встановлює готовий
пакет у `%LOCALAPPDATA%\Programs\ML MicrOptik`, створює ярлики з іконкою та
запускає програму.

## Повна інструкція оператора

Український HTML-посібник із поясненням кожної кнопки, усіх вкладок і
детальним розділом Analysis:

```text
..\TRAINING_MANUAL.html
```

Поруч із ним зберігаються знімки інтерфейсу в `QT\docs\images`. Відкривай
`TRAINING_MANUAL.html` у браузері. Повна інструкція доступна безпосередньо в
застосунку через кнопку `Full User Guide` у вікні Help.
`Help` у програмі.

Окрема двомовна інструкція тільки для очищення, перевірки та виправлення
dataset через Analysis. При відкритті першою показується English; мову можна
перемкнути на Українська:

```text
QT\ANALYSIS_GUIDE_UA.html
```

Qt-програма використовує:

- `QT/settings.json`;
- `QT/app.log`;
- `QT/backend.py` та `QT/train_model.py`;
- вибрану папку датасету з `SAMPLES` і файлами моделей.
