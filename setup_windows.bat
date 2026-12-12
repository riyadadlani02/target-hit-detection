@echo off
rem One-time setup of the Master Control System on the range PC (Toughbook FZ-40, Windows 10/11).
rem Needs Python 3.11 from python.org and an internet connection this once.
cd /d "%~dp0"

py -3.11 --version >nul 2>&1 || (
  echo Python 3.11 was not found. Install it from https://www.python.org/downloads/windows/
  echo and tick "Add python.exe to PATH" and "py launcher", then run this again.
  pause & exit /b 1
)

if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv || (echo Could not create .venv & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || (echo Package install failed. & pause & exit /b 1)

echo Downloading Meta SAM 2.1 (hole outlines) once, so the range PC can run offline...
.venv\Scripts\python.exe -c "from target_hits import HoleOutliner, DEFAULTS; HoleOutliner(DEFAULTS['sam_model'])" ^
  || echo SAM 2.1 did not download: the console still runs, without hole outlines.

echo Running the detector self-check (a few minutes)...
.venv\Scripts\python.exe test_target_hits.py || (echo SELF-CHECK FAILED: do not use on the range yet. & pause & exit /b 1)

echo Setup finished. Start the console with run_master_control.bat
pause
