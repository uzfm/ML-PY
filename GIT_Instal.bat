@echo off
chcp 65001 >nul
echo ============================================
echo Виберіть дію:
echo [1] Налаштування Git і відправка змін до репозиторію
echo [2] Видалення гілки main і перейменування поточної гілки
echo [3] Створення нової гілки без історії (orphan branch)
echo ============================================
set /p choice=Введіть номер дії (1, 2 або 3): 

if "%choice%"=="1" goto setup_git
if "%choice%"=="2" goto manage_branches
if "%choice%"=="3" goto orphan_branch

echo ❌ Невірний вибір. Спробуйте ще раз.
pause
exit /b

:setup_git
echo ============================================
echo Налаштування Git і відправка змін до репозиторію
echo ============================================

REM Налаштування імені користувача для Git
git config user.name "uzfm"
git config user.email "uzfm@ukr.net"

REM Перевірка підключення до віддаленого репозиторію
git remote -v

REM Перейменування основної гілки на main (якщо потрібно)
git branch -M main

REM Відправка змін до віддаленого репозиторію
git push -u origin main

REM Перевірка статусу репозиторію
git status

echo ============================================
echo Налаштування завершено!
pause
exit /b

:manage_branches
echo ============================================
echo Видалення гілки main і перейменування поточної гілки
echo ============================================

REM Видалення локальної гілки main
git branch -D main
if %errorlevel% neq 0 (
    echo ❌ Не вдалося видалити гілку main. Переконайтеся, що ви не перебуваєте в цій гілці.
    pause
    exit /b
)

REM Перейменування поточної гілки на main
git branch -m main
if %errorlevel% neq 0 (
    echo ❌ Не вдалося перейменувати гілку. Перевірте, чи ви перебуваєте в потрібній гілці.
    pause
    exit /b
)

REM Завантаження нової гілки main на сервер
git push origin main --force
if %errorlevel% neq 0 (
    echo ❌ Не вдалося завантажити гілку main на сервер.
    pause
    exit /b
)

REM Видалення старої гілки main на сервері (якщо потрібно)
git push origin --delete main
if %errorlevel% neq 0 (
    echo ❌ Не вдалося видалити стару гілку main на сервері.
    pause
    exit /b
)

echo ============================================
echo Гілка main успішно перейменована і завантажена!
pause
exit /b

:orphan_branch
echo ============================================
echo Створення нової гілки без історії (orphan branch)
echo ============================================

REM Створення нової гілки без історії
git checkout --orphan clean-branch
if %errorlevel% neq 0 (
    echo ❌ Не вдалося створити нову гілку без історії.
    pause
    exit /b
)

REM Додавання всіх файлів
git add .
if %errorlevel% neq 0 (
    echo ❌ Не вдалося додати файли до нової гілки.
    pause
    exit /b
)

REM Створення нового коміту
git commit -m "Створено нову гілку без історії"
if %errorlevel% neq 0 (
    echo ❌ Не вдалося створити коміт.
    pause
    exit /b
)

REM Видалення старої гілки BRANCH-19.04.2025 локально
git branch -D BRANCH-19.04.2025
if %errorlevel% neq 0 (
    echo ❌ Не вдалося видалити стару гілку BRANCH-19.04.2025.
    pause
    exit /b
)

REM Завантаження нової гілки на сервер
git push origin clean-branch --force
if %errorlevel% neq 0 (
    echo ❌ Не вдалося завантажити нову гілку на сервер.
    pause
    exit /b
)

REM Перейменування нової гілки на BRANCH-19.04.2025
git branch -m BRANCH-19.04.2025
git push origin BRANCH-19.04.2025 --force

echo ============================================
echo Нова гілка без історії успішно створена і завантажена!
pause
exit /b


Ось оновлений код для вашого файлу GIT_Instal.bat. Я додам його прямо у файл:

```bat
@echo off
chcp 65001 >nul
echo ============================================
echo Виберіть дію:
echo [1] Налаштування Git і відправка змін до репозиторію
echo [2] Видалення гілки main і перейменування поточної гілки
echo [3] Створення нової гілки без історії (orphan branch)
echo ============================================
set /p choice=Введіть номер дії (1, 2 або 3): 

if "%choice%"=="1" goto setup_git
if "%choice%"=="2" goto manage_branches
if "%choice%"=="3" goto orphan_branch

echo ❌ Невірний вибір. Спробуйте ще раз.
pause
exit /b

:setup_git
echo ============================================
echo Налаштування Git і відправка змін до репозиторію
echo ============================================

REM Налаштування імені користувача для Git
git config user.name "uzfm"
git config user.email "uzfm@ukr.net"

REM Перевірка підключення до віддаленого репозиторію
git remote -v

REM Перейменування основної гілки на main (якщо потрібно)
git branch -M main

REM Відправка змін до віддаленого репозиторію
git push -u origin main

REM Перевірка статусу репозиторію
git status

echo ============================================
echo Налаштування завершено!
pause
exit /b

:manage_branches
echo ============================================
echo Видалення гілки main і перейменування поточної гілки
echo ============================================

REM Видалення локальної гілки main
git branch -D main
if %errorlevel% neq 0 (
    echo ❌ Не вдалося видалити гілку main. Переконайтеся, що ви не перебуваєте в цій гілці.
    pause
    exit /b
)

REM Перейменування поточної гілки на main
git branch -m main
if %errorlevel% neq 0 (
    echo ❌ Не вдалося перейменувати гілку. Перевірте, чи ви перебуваєте в потрібній гілці.
    pause
    exit /b
)

REM Завантаження нової гілки main на сервер
git push origin main --force
if %errorlevel% neq 0 (
    echo ❌ Не вдалося завантажити гілку main на сервер.
    pause
    exit /b
)

REM Видалення старої гілки main на сервері (якщо потрібно)
git push origin --delete main
if %errorlevel% neq 0 (
    echo ❌ Не вдалося видалити стару гілку main на сервері.
    pause
    exit /b
)

echo ============================================
echo Гілка main успішно перейменована і завантажена!
pause
exit /b

:orphan_branch
echo ============================================
echo Створення нової гілки без історії (orphan branch)
echo ============================================

REM Створення нової гілки без історії
git checkout --orphan clean-branch
if %errorlevel% neq 0 (
    echo ❌ Не вдалося створити нову гілку без історії.
    pause
    exit /b
)

REM Додавання всіх файлів
git add .
if %errorlevel% neq 0 (
    echo ❌ Не вдалося додати файли до нової гілки.
    pause
    exit /b
)

REM Створення нового коміту
git commit -m "Створено нову гілку без історії"
if %errorlevel% neq 0 (
    echo ❌ Не вдалося створити коміт.
    pause
    exit /b
)

REM Видалення старої гілки BRANCH-19.04.2025 локально
git branch -D BRANCH-19.04.2025
if %errorlevel% neq 0 (
    echo ❌ Не вдалося видалити стару гілку BRANCH-19.04.2025.
    pause
    exit /b
)

REM Завантаження нової гілки на сервер
git push origin clean-branch --force
if %errorlevel% neq 0 (
    echo ❌ Не вдалося завантажити нову гілку на сервер.
    pause
    exit /b
)

REM Перейменування нової гілки на BRANCH-19.04.2025
git branch -m BRANCH-19.04.2025
git push origin BRANCH-19.04.2025 --force

echo ============================================
echo Нова гілка без історії успішно створена і завантажена!
pause
exit /b
```

REM ============================================================
REM FILE: GIT_Instal.bat
REM DESCRIPTION:
REM This script provides an interactive menu for performing 
REM common Git operations. It automates tasks and ensures 
REM error handling for a smoother workflow.
REM 
REM FEATURES:
REM 1. Interactive Action Selection:
REM    - [1] Configure Git and push changes.
REM    - [2] Delete the 'main' branch and rename the current branch.
REM    - [3] Create a new orphan branch (branch without history).
REM 
REM 2. Error Checking:
REM    - Each command checks for successful execution.
REM    - If an error occurs, an appropriate message is displayed, 
REM      and execution stops.
REM 
REM 3. Automation:
REM    - All actions are executed automatically after selection, 
REM      without requiring manual command input.
REM 
REM USAGE:
REM 1. Save the file.
REM 2. Run the file by double-clicking it.
REM 3. Select an action by entering `1`, `2`, or `3`.
REM 4. Wait for the selected operation to complete.
REM ============================================================
REM ============================================================
REM ФАЙЛ: GIT_Instal.bat
REM ОПИС:
REM Цей скрипт надає інтерактивне меню для виконання 
REM поширених операцій Git. Він автоматизує завдання та забезпечує 
REM обробку помилок для більш плавного робочого процесу.
REM 
REM МОЖЛИВОСТІ:
REM 1. Інтерактивний вибір дії:
REM    - [1] Налаштування Git і відправка змін.
REM    - [2] Видалення гілки 'main' і перейменування поточної гілки.
REM    - [3] Створення нової гілки без історії (orphan branch).
REM 
REM 2. Перевірка помилок:
REM    - Кожна команда перевіряє успішність виконання.
REM    - У разі помилки виводиться відповідне повідомлення, 
REM      і виконання зупиняється.
REM 
REM 3. Автоматизація:
REM    - Усі дії виконуються автоматично після вибору, 
REM      без необхідності ручного введення команд.
REM 
REM ВИКОРИСТАННЯ:
REM 1. Збережіть файл.
REM 2. Запустіть файл подвійним кліком.
REM 3. Виберіть дію, ввівши `1`, `2` або `3`.
REM 4. Дочекайтеся завершення виконання обраної операції.
REM ============================================================
