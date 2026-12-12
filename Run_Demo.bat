@echo off
cd /d "%~dp0"
echo Starting Diabetes Risk Demo App...
echo (Your browser will open automatically. Keep this window open while using the app.)
echo.
python -m streamlit run app.py --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo Failed to start. Make sure dependencies are installed: pip install -r requirements.txt
    pause
)
