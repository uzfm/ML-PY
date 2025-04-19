
# Перевірка встановлених бібліотек:
  `Виконайте команду щоб створити файл`  
   pip freeze > requirements.txt
  `Виконати команду щоб встановити усі бібліотеки`
  pip install -r [requirements.txt](http://_vscodecontentref_/2)


# Інструкція для встановлення Python і бібліотек

## 1. Встановлення Python
1. Завантажте та встановіть Python:
   - Перейдіть на офіційний сайт Python: https://www.python.org/downloads/
   - Завантажте Python версії **3.9.0** (або іншої, яка використовується у вашому проєкті).
   - Під час встановлення обов'язково виберіть опцію **"Add Python to PATH"**.

2. Перевірте, чи Python встановлений:
   - Відкрийте термінал (Command Prompt) і виконайте команду:
     ```
     python --version
     ```
   - Ви повинні побачити щось на кшталт: `Python 3.9.0`.

---

## 2. Встановлення менеджера пакетів `pip`
1. Перевірте, чи `pip` встановлений:
   - Виконайте команду:
     ```
     pip --version
     ```
   - Якщо `pip` не встановлений, виконайте:
     ```
     python -m ensurepip --upgrade
     ```

2. Оновіть `pip` до останньої версії:
   - Виконайте команду:
     ```
     python -m pip install --upgrade pip
     ```

---

## 3. Встановлення бібліотек із `requirements.txt`
1. Скопіюйте файл `requirements.txt` у ту саму папку, де ви працюєте.

2. Встановіть бібліотеки:
   - Виконайте команду:
     ```
     pip install -r [requirements.txt](http://_vscodecontentref_/1)
     ```

3. Перевірте встановлені бібліотеки:
   - Виконайте команду:
     ```
     pip freeze
     ```
   - Переконайтеся, що всі бібліотеки з `requirements.txt` встановлені.

---

## 4. Додаткові перевірки
1. Перевірте TensorFlow:
   - Виконайте команду:
     ```
     python -c "import tensorflow as tf; print(tf.__version__)"
     ```
   - Ви повинні побачити версію TensorFlow, наприклад: `2.10.0`.

2. Перевірте інші бібліотеки:
   - Ви можете перевірити, чи встановлені інші бібліотеки, наприклад:
     ```
     python -c "import numpy; print(numpy.__version__)"
     python -c "import keras; print(keras.__version__)"
     ```

---

## 5. Автоматизація процесу
Для автоматизації встановлення Python і бібліотек можна створити `.bat` файл.

### Файл `setup.bat`:
```bat
@echo off
echo Встановлення Python і бібліотек...

REM Завантажте Python (заздалегідь підготуйте інсталятор Python у цій папці)
python-3.9.0-amd64.exe /quiet InstallAllUsers=1 PrependPath=1

REM Перевірте версію Python
python --version

REM Оновіть pip
python -m pip install --upgrade pip

REM Встановіть бібліотеки з [requirements.txt](http://_vscodecontentref_/2)
pip install -r [requirements.txt](http://_vscodecontentref_/3)

echo Встановлення завершено!
pause