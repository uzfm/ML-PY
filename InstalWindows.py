import subprocess
import os
import sys

# Встановлюємо кодування для stdout
if os.name == 'nt':
    os.system('chcp 65001 > NUL')  # Перемикаємо cmd на UTF-8
    sys.stdout.reconfigure(encoding='utf-8')  # Для Python 3.7+ 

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

# Додаткові файли, які потрібно включити
additional_files = [
    "konvertToOnix.py",  # Додайте інші файли, якщо потрібно
]

# Перевірка наявності PyInstaller
try:
    subprocess.run(["pyinstaller", "--version"], check=True)
except FileNotFoundError:
    print("❌ PyInstaller не знайдено. Будь ласка, встановіть його за допомогою 'pip install pyinstaller'.")
    print("❌ Не забути  додати шлях-| $env:PATH += ';C:\\Users\\Yurii\\AppData\\Roaming\\Python\\Python39\\Scripts'")
    print("❌ Перевіряє чи встановлено пакет-| pyinstaller --version")
    sys.exit(1)

# Перевірка наявності файлу іконки
icon_path = os.path.abspath(icon_file)
print(f"🔍 Шлях до файлу іконки: {icon_path}")
if not os.path.exists(icon_path):
    print(f"❌ Файл іконки не знайдено: {icon_path}")
    sys.exit(1)

# Формуємо список команд для додавання додаткових файлів
add_data_commands = []
for file in additional_files:
    file_path = os.path.abspath(file)
    if os.path.exists(file_path):
        add_data_commands.extend(["--add-data", f"{file_path};."])
    else:
        print(f"⚠️ Попередження: Файл {file} не знайдено і не буде включений.")

# Команда для компіляції за допомогою PyInstaller
command = [
    "pyinstaller",
    "--name", exe_name,
    "--onefile",  # Один файл
    "--console",  # Для показу терміналу (використовуйте "--windowed" для приховування терміналу)
    "--icon", icon_path,
    "--exclude-module", "matplotlib",  # Виключаємо matplotlib, якщо не потрібен
    *add_data_commands,  # Додаємо додаткові файли
    source_file
]

# Виведення команди для налагодження
print(f"⚙️ Команда для виконання: {command}")

# Змінюємо поточний каталог на папку з файлами
os.chdir(current_directory)

# Запускаємо команду та виводимо її результат
result = subprocess.run(command, shell=True, capture_output=True, text=True)
print(f"📥 stdout:\n{result.stdout}")
print(f"⚠️ stderr:\n{result.stderr}")

# Перевіряємо, чи виникла помилка
if result.returncode != 0:
    print("❌ Помилка під час виконання команди:")
    print(result.stderr)
else:
    print("✅ Команда виконана успішно. Ваш файл .exe створено!")

    print(f"📂 Знайдіть його в папці 'dist' у вашій робочій директорії.")
    print(f"📂 Шлях: {os.path.join(current_directory, 'dist', exe_name)}")
    print(f"📂 Використовуйте команду 'cd dist' для переходу до папки з .exe файлом.")
    print(f"📂 Використовуйте команду '.\\{exe_name}' для запуску програми.")
    print(f"📂 Використовуйте команду 'pyinstaller --clean' для очищення папки dist.")
    print(f"📂 Використовуйте команду 'pyinstaller --clean --noconfirm' для очищення папки dist без підтвердження.")
    print(f"📂 Використовуйте команду 'pyinstaller --clean --noconfirm --onefile' для очищення папки dist без підтвердження і створення одного файлу .exe.")
    print(f"📂 Використовуйте команду 'pyinstaller --clean --noconfirm --onefile --windowed' для очищення папки dist без підтвердження і створення одного файлу .exe без терміналу.")
input(f"🚪 Press Enter to exit... ")