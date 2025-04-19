import subprocess
import os
import sys
from tkinter import Tk, filedialog, simpledialog

# Встановлюємо кодування для stdout
if os.name == 'nt':
    os.system('chcp 65001 > NUL')  # Перемикаємо cmd на UTF-8
    sys.stdout.reconfigure(encoding='utf-8')  # Для Python 3.7+

# Ініціалізація Tkinter
root = Tk()
root.withdraw()  # Ховаємо головне вікно

# Вибір основного файлу
source_file = filedialog.askopenfilename(
    title=" 📥 Виберіть основний файл для компіляції",
    filetypes=[("Python Files main", "*.py")]
)
if not source_file:
    print("❌ Основний файл не вибрано. Завершення програми.")
    sys.exit(1)

# Вибір додаткових файлів
additional_files = filedialog.askopenfilenames(
    title=" 📥 Виберіть додаткові файли для створення програми (можна пропустити)",
    filetypes=[("Any Election files", "*.*")]
)

# Вибір іконки
icon_file = filedialog.askopenfilename(
    title="Виберіть файл іконки (можна пропустити)",
    filetypes=[("Icon Files", "*.ico")]
)

# Введення назви програми (за замовчуванням "ML")
exe_name = simpledialog.askstring("Назва програми", "Введіть назву програми (за замовчуванням: ML):", initialvalue="ML")
if not exe_name:
    exe_name = "ML"  # Використовуємо "ML" за замовчуванням

# Вибір папки для збереження програми
output_directory = filedialog.askdirectory(
    title="📂 Виберіть папку для збереження створеної програми"
)
if not output_directory:
    print("❌ Папка для збереження не вибрана. Завершення програми.")
    sys.exit(1)

# Шлях до папки, де розташовані ваші файли
current_directory = os.path.dirname(os.path.abspath(__file__))

# Збільшення ліміту рекурсії
sys.setrecursionlimit(5000)

# Перевірка наявності PyInstaller
try:
    subprocess.run(["pyinstaller", "--version"], check=True)
except FileNotFoundError:
    print("❌ PyInstaller не знайдено. Будь ласка, встановіть його за допомогою 'pip install pyinstaller'.")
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
    f"--distpath={output_directory}"  # Вказуємо папку для збереження
]

# Додаємо іконку, якщо вона вибрана
if icon_file:
    icon_path = os.path.abspath(icon_file)
    if os.path.exists(icon_path):
        command.extend(["--icon", icon_path])
    else:
        print(f"⚠️ Попередження: Файл іконки {icon_file} не знайдено. Іконка не буде додана.")

# Додаємо додаткові файли
command.extend(add_data_commands)

# Додаємо основний файл
command.append(source_file)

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
    print(f"✅ Команда виконана успішно. Ваш файл .exe створено в папці: {output_directory}")

input(f"🚪 Press Enter to exit... ")