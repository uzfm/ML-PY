@echo off
chcp 65001 >nul
echo ============================================
echo Автоматичне встановлення Python, Windows Terminal і бібліотек
echo ============================================

REM Перевірка наявності архіву
if not exist "python-3.9.0-amd64.exe" (
    echo ❌ Архів installer.zip не знайдено. Помістіть його у цю папку.
    pause
    exit /b
)


REM Встановлення Python
if exist python-3.9.0-amd64.exe (
    echo 🔄 Встановлення Python...
    python-3.9.0-amd64.exe /quiet InstallAllUsers=1 PrependPath=1
) else (
    echo ❌ Інсталятор Python не знайдено. Перевірте, чи файл python-3.9.0-amd64.exe є в папці.
)

REM Перевірка встановлення Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python не встановлений або не доданий до PATH.
) else (
    echo ✅ Python встановлений.
)

REM Встановлення Windows Terminal
if exist WindowsTerminalInstaller.exe (
    echo 🔄 Встановлення Windows Terminal...
    WindowsTerminalInstaller.exe /quiet
) else (
    echo ❌ Інсталятор Windows Terminal не знайдено. Перевірте, чи файл WindowsTerminalInstaller.exe є в папці.
)

REM Оновлення pip
echo 🔄 Оновлення pip...
python -m pip install --upgrade pip

REM Перевірка наявності requirements.txt
if not exist requirements.txt (
    echo ❌ Файл requirements.txt не знайдено. Помістіть його у цю папку.
    pause
    exit /b
)

REM Встановлення бібліотек із requirements.txt
echo 🔄 Встановлення бібліотек із requirements.txt...
pip install -r requirements.txt

REM Перевірка встановлених бібліотек
echo ============================================
echo Перевірка встановлених бібліотек:
pip freeze
echo ============================================

echo ✅ Усі бібліотеки встановлені успішно!
pause