@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
set PYTHONPATH=%CD%
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m src.realtime.server --live-model tristream --port 8766 --lock-model %*
) else (
    python -m src.realtime.server --live-model tristream --port 8766 --lock-model %*
)
pause
