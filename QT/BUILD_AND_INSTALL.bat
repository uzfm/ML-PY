@echo off
setlocal
cd /d "%~dp0"
title ML MicrOptik - Build and Install

python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :error

python installer.py
if errorlevel 1 goto :error

echo.
echo Build completed. Desktop and Start Menu shortcuts were created.
pause
exit /b 0

:error
echo.
echo Build or installation failed. See the messages above.
pause
exit /b 1
