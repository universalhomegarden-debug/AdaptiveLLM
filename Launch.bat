@echo off
title LLM Demo
cd /d "%~dp0"

echo =====================================
echo          LLM DEMO LAUNCHER
echo =====================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found!
    pause
    exit /b 1
)

.venv\Scripts\python.exe chat.py -i -n 300 -t 0.9

echo.
echo LLM Demo has exited.
pause
