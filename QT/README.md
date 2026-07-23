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
`AI.ico` на робочий стіл та в меню «Пуск». Серед них буде також ярлик
«Uninstall ML MicrOptik» для видалення програми.

Щоб видалити програму, достатньо відкрити ярлик «Uninstall ML MicrOptik»
або запустити файл `QT\dist\ML_MicrOptik\UNINSTALL_ML_MICROPTIK.cmd`.

Для перенесення на комп'ютер без Python потрібно копіювати всю папку
`QT\dist\ML_MicrOptik`, а не один EXE. На іншому комп'ютері запусти з цієї
папки `INSTALL_ON_THIS_PC.cmd`. Він не використовує Python: встановлює готовий
пакет у `%LOCALAPPDATA%\Programs\ML MicrOptik`, створює ярлики з іконкою та
запускає програму.

Qt-версія використовує спільні з основною програмою:

- `my_project/settings.json`;
- `my_project/app.log`;
- Python backend навчання й аналізу;
- папки `SAMPLES`, `Loader` і файли моделей.
