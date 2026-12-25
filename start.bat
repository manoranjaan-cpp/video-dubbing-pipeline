@echo off
setlocal
cd /d "%~dp0"
title Video dubbing - keep this window open
set "PYTHONUTF8=1"
set "PIP_CACHE_DIR=%~dp0.cache\pip"
if not exist ".cache\tmp" mkdir ".cache\tmp"

if exist ".venv\installed.txt" goto run

echo.
echo  First start: this app needs to install its Python packages.
echo  They go into this folder only (about 2.5 GB) and need the internet.
echo.
choice /M " Install them now"
if errorlevel 2 exit /b 1
where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo  Python was not found. Install Python 3.11 from https://www.python.org
  echo  and tick "Add python.exe to PATH", then start this file again.
  pause
  exit /b 1
)
set "TEMP=%~dp0.cache\tmp"
set "TMP=%~dp0.cache\tmp"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo  The installation failed. Check your internet connection and try again.
  pause
  exit /b 1
)
echo ok> ".venv\installed.txt"

:run
".venv\Scripts\python.exe" -m app.main
echo.
echo  The app has stopped.
pause
