@echo off
setlocal
cd /d "%~dp0\my_project"
echo Starting ML Trainer...
python -B app.py
echo.
echo Exit code: %errorlevel%
echo See my_project\app.log for details.
pause
