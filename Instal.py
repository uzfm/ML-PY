# Instal.py

import subprocess
import os
import sys

# Замініть "TenserflowML.py" на ваш файл, який ви хочете скомпілювати
source_file = "TenserflowML.py"

# Шлях до папки, де розташовані ваші файли
current_directory = os.path.dirname(os.path.abspath(__file__))

# Збільшення ліміту рекурсії
sys.setrecursionlimit(5000)

# Назва вихідного .exe файлу
exe_name = "ML"
# Ім'я файлу іконки
icon_file = "AI.ico"

# Перевірка наявності PyInstaller
try:
    
    subprocess.run(["pyinstaller", "--version"], check=True)
except FileNotFoundError:
    print("PyInstaller не знайдено. Будь ласка, встановіть його за допомогою 'pip install pyinstaller'.")
    sys.exit(1)


# Перевірка наявності файлу іконки
icon_path = os.path.abspath(icon_file)
print(f"Шлях до файлу іконки: {icon_path}")
if not os.path.exists(icon_path):
    print(f"Файл іконки не знайдено: {icon_path}")
    sys.exit(1)

# Команда для компіляції за допомогою PyInstaller
command = [
    "pyinstaller",
    "--name", exe_name,
    "--onefile",
    "--icon", icon_path,
    "--exclude-module", "tkinter",
    "--exclude-module", "matplotlib",
    source_file
]

# Виведення команди для налагодження
print(f"Команда для виконання: {command}")

# Змінюємо поточний каталог на папку з файлами
os.chdir(current_directory)

# Запускаємо команду та виводимо її результат
result = subprocess.run(command, shell=True, capture_output=True, text=True)
print("stdout:", result.stdout)
print("stderr:", result.stderr)

# Перевіряємо, чи виникла помилка
if result.returncode != 0:
    print("Помилка під час виконання команди:")
    print(result.stderr)
else:
    print("Команда виконана успішно.")
