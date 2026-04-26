@echo off
setlocal
cd /d "%~dp0"
echo ===================================================
echo   Virtual Eyewear Try-On — Launcher
echo ===================================================
echo.
echo 1. Stopping any existing instances...
taskkill /F /IM python.exe /T >nul 2>&1

echo 2. Activating environment...
if not exist venv\Scripts\activate (
    echo Error: Virtual environment not found! 
    pause
    exit /b
)
call venv\Scripts\activate

echo 3. Launching application...
echo (The first run will take time to download models)
python app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Application crashed. Check the messages above.
)
pause
