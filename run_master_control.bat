@echo off
rem Starts the Master Control System. The small console window stays minimised; if the program
rem ever stops, its error message is in that window.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
start "Master Control System" /min .venv\Scripts\python.exe master_control.py lanes.json
