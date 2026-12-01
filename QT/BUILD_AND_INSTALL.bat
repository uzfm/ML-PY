@echo off
setlocal
cd /d "%~dp0"
title ML MicrOptik - Build and Install

where python >nul 2>&1
if errorlevel 1 (
  echo.
  echo This file is for the developer PC and requires Python.
  echo.
  echo Do not run BUILD_AND_INSTALL.bat on a clean user PC.
  echo Run this file instead:
  echo   dist\ML_MicrOptik\INSTALL_ON_THIS_PC.cmd
  echo.
  echo It installs the ready-to-use program without Python.
  pause
  exit /b 2
)

python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :error

python installer.py
if errorlevel 1 goto :error

set "INSTALLER_EXE=%~dp0dist\ML_MicrOptik\ML_MicrOptik_Installer.exe"
if exist "%INSTALLER_EXE%" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$desktop=[Environment]::GetFolderPath('Desktop'); foreach($old in @((Join-Path $desktop 'ML MicrOptik Installer.lnk'),(Join-Path $desktop 'ML MicrOptik Setup.lnk'),(Join-Path $desktop 'Uninstall ML MicrOptik.lnk'))){if(Test-Path $old){Remove-Item $old -Force}}"
)

echo.
echo Build completed. The installer EXE was created. Only the application shortcut is placed on the desktop.
pause
exit /b 0

:error
echo.
echo Build or installation failed. See the messages above.
pause
exit /b 1
