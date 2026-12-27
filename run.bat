@echo off
REM Start TuniEstate locally (Windows)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
echo.
echo   App:  http://localhost:8000
echo   Docs: http://localhost:8000/docs
echo.
uvicorn app.backend.api.main:app --reload --port 8000
