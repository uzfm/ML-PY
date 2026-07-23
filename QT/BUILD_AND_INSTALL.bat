@echo off
setlocal
cd /d "%~dp0"
title ML MicrOptik - Build and Install

python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :error

python installer.py
if errorlevel 1 goto :error

set "SETUP_EXE=%~dp0dist\ML_MicrOptik\ML_MicrOptik_Setup.exe"
if exist "%SETUP_EXE%" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$shell=New-Object -ComObject WScript.Shell; $desktop=[Environment]::GetFolderPath('Desktop'); $path=Join-Path $desktop 'ML MicrOptik Setup.lnk'; $shortcut=$shell.CreateShortcut($path); $shortcut.TargetPath='%SETUP_EXE%'; $shortcut.WorkingDirectory=(Split-Path '%SETUP_EXE%'); $shortcut.IconLocation='%SETUP_EXE%,0'; $shortcut.Description='ML MicrOptik Setup'; $shortcut.Save()"
)

echo.
echo Build completed. The installer EXE was created and a desktop shortcut was added.
pause
exit /b 0

:error
echo.
echo Build or installation failed. See the messages above.
pause
exit /b 1
