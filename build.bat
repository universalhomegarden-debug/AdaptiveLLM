@echo off
setlocal EnableDelayedExpansion
title AdaptiveLLM build
cd /d "%~dp0"

echo ============================================
echo   AdaptiveLLM build (PyInstaller, onedir)
echo ============================================
echo.

set PY=.venv\Scripts\python.exe

if not exist "%PY%" (
    echo ERROR: virtual environment not found at .venv
    echo Create it and install requirements first.
    pause
    exit /b 1
)

echo [1/5] Checking build dependencies...
"%PY%" -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo Installing PyInstaller...
    "%PY%" -m pip install pyinstaller || goto :fail
)

echo [2/5] Generating icon assets...
if not exist assets\icon.ico (
    "%PY%" assets\make_icon.py || goto :fail
)

echo [3/5] Cleaning old build output...
if exist build rmdir /s /q build
if exist dist\AdaptiveLLM rmdir /s /q dist\AdaptiveLLM

echo [4/5] Running PyInstaller (this can take several minutes)...
"%PY%" -m PyInstaller AdaptiveLLM.spec --noconfirm --clean || goto :fail

if not exist "dist\AdaptiveLLM\AdaptiveLLM.exe" (
    echo ERROR: expected executable was not produced.
    goto :fail
)

echo [5/5] Copying model weights into the bundle...
if exist "smollm2-360m-instruct" (
    if not exist "dist\AdaptiveLLM\model" (
        xcopy /E /I /Y "smollm2-360m-instruct" "dist\AdaptiveLLM\model" >nul
        echo Model copied to dist\AdaptiveLLM\model
    ) else (
        echo Model directory already present, leaving it untouched.
    )
) else (
    echo WARNING: smollm2-360m-instruct not found; the app will fall back to
    echo          the Hugging Face cache or the configured model name.
)

echo.
echo Running packaged self-test...
"dist\AdaptiveLLM\AdaptiveLLM.exe" --selftest
if errorlevel 1 (
    echo WARNING: self-test returned a non-zero exit code.
) else (
    type "%LOCALAPPDATA%\AdaptiveLLM\logs\selftest.json" 2>nul
)

echo.
echo ============================================
echo   BUILD COMPLETE
echo   Executable: dist\AdaptiveLLM\AdaptiveLLM.exe
echo ============================================
pause
exit /b 0

:fail
echo.
echo BUILD FAILED
pause
exit /b 1
