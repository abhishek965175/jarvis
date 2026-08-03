@echo off
title J.A.R.V.I.S Launcher
cd /d "%~dp0"

echo ========================================================
echo               Starting J.A.R.V.I.S...
echo ========================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH!
    echo Please install Python 3.10 or newer from https://python.org
    pause
    exit /b 1
)

:: Create virtual environment if missing
if not exist ".venv" (
    echo [INFO] Creating Python virtual environment (.venv)...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

:: Activate virtual environment
call .venv\Scripts\activate.bat

:: Install / verify dependencies
echo [INFO] Verifying and installing dependencies from requirements.txt...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt

:: Auto-create .env if missing
if not exist ".env" (
    if exist ".env.example" (
        echo [INFO] Creating .env file from .env.example...
        copy .env.example .env >nul
        echo [IMPORTANT] Please edit .env and set your GROQ_API_KEY!
    )
)

echo.
echo [INFO] Launching J.A.R.V.I.S...
echo.

python launcher.py

pause
