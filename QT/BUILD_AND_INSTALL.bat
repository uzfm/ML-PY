@echo off
setlocal
set "QT_DIR=%~dp0"
pushd "%QT_DIR%"
title ML MicrOptik - Build and Install

where python >nul 2>&1
if errorlevel 1 (
  echo.
  echo This file is for the developer PC and requires Python.
  echo.
  echo BUILD_AND_INSTALL.bat is for the developer PC only.
  popd
  pause
  exit /b 2
)

python -m pip install -r "%QT_DIR%requirements.txt" pyinstaller
if errorlevel 1 goto :error

python "%QT_DIR%installer.py"
if errorlevel 1 goto :error

set "PACKAGE_DIR=%QT_DIR%dist\ML_MicrOptik"
set "APP_EXE=%PACKAGE_DIR%\ML_MicrOptik.exe"
set "OFFLINE_INSTALLER=%PACKAGE_DIR%\INSTALL_ON_THIS_PC.cmd"
set "GUI_INSTALLER=%PACKAGE_DIR%\ML_MicrOptik_Installer.exe"
if not exist "%APP_EXE%" goto :error
if not exist "%OFFLINE_INSTALLER%" goto :error
if not exist "%GUI_INSTALLER%" goto :error

if exist "%QT_DIR%dist\ML_MicrOptik_Installer.exe" (
  del /f /q "%QT_DIR%dist\ML_MicrOptik_Installer.exe"
)

echo.
echo Build completed successfully.
echo Ready package: "%PACKAGE_DIR%"
echo For another PC copy the whole package folder and run INSTALL_ON_THIS_PC.cmd.
popd
pause
exit /b 0

:error
echo.
echo Build or installation failed. See the messages above.
popd
pause
exit /b 1
