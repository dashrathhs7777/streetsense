@echo off
REM ====================================================================
REM  Audio Aura - launch the React website + the model API together.
REM  Double-click this file. Two windows open and STAY open.
REM  Closing those windows stops the servers.
REM ====================================================================
cd /d "%~dp0"

echo Starting the model API (port 8000)...
start "Audio Aura - Model API"  cmd /k "uvicorn server.api:app --port 8000"

echo Waiting for the API to boot...
timeout /t 4 >nul

echo Starting the website (port 5173)...
start "Audio Aura - Website"  cmd /k "cd web && npm run dev"

echo.
echo ============================================================
echo  Two windows are now open:
echo    1) Model API   -> http://127.0.0.1:8000
echo    2) Website     -> http://localhost:5173
echo.
echo  Open the website link in your browser.
echo  To STOP everything: close both of those windows.
echo ============================================================
echo.
pause
