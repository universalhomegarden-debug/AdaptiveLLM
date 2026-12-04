@echo off
rem Launch the AdaptiveLLM desktop UI from source (no console window).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo ERROR: virtual environment not found at .venv
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" desktop.py --fullscreen
exit /b 0
