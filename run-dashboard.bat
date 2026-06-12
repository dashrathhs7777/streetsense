@echo off
REM ====================================================================
REM  Audio Aura - launch the Streamlit dashboard (single app, no API).
REM  Double-click this file. One window opens and STAYS open.
REM  Closing that window stops the app.
REM ====================================================================
cd /d "%~dp0"

echo Starting the Streamlit dashboard...
echo It will open in your browser at http://localhost:8501
echo To STOP it: close this window (or press Ctrl+C).
echo.
streamlit run app.py
pause
