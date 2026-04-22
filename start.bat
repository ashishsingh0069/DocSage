@echo off
echo.
echo  =============================================
echo   DocSage -- Hallucination-Safe PDF Intelligence
echo  =============================================
echo.

:: Start the FastAPI backend in a new window
start "DocSage API" cmd /k "cd /d %~dp0 && uvicorn api.main:app --reload --port 8000"

:: Give the backend 3 seconds to boot
timeout /t 3 /nobreak > nul

:: Start the Streamlit frontend
echo  Starting Streamlit frontend...
streamlit run frontend/app.py --server.port 8501

echo.
echo  DocSage stopped.
pause
