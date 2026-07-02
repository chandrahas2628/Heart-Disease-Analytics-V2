@echo off
title Heart Disease Analytics V2

cd /d "%~dp0"

echo ==========================================
echo      Heart Disease Analytics V2
echo ==========================================
echo.

python --version >nul 2>&1

if errorlevel 1 (
    echo Python is not installed.
    pause
    exit
)

echo Starting Flask Server...
start http://127.0.0.1:5000

python app.py

pause