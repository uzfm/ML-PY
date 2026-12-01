@echo off
setlocal
cd /d "%~dp0"
title ML MicrOptik - Build and Install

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
