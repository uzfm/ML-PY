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
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$shell=New-Object -ComObject WScript.Shell; $desktop=[Environment]::GetFolderPath('Desktop'); foreach($old in @((Join-Path $desktop 'ML MicrOptik Setup.lnk'),(Join-Path $desktop 'Uninstall ML MicrOptik.lnk'))){if(Test-Path $old){Remove-Item $old -Force}}; $path=Join-Path $desktop 'ML MicrOptik Installer.lnk'; $shortcut=$shell.CreateShortcut($path); $shortcut.TargetPath='%INSTALLER_EXE%'; $shortcut.WorkingDirectory=(Split-Path '%INSTALLER_EXE%'); $shortcut.IconLocation='%INSTALLER_EXE%,0'; $shortcut.Description='ML MicrOptik Installer'; $shortcut.Save()"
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
