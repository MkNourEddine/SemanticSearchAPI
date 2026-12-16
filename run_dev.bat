@echo off
REM Semantic Search API - Development Server
REM Activates venv and starts uvicorn with hot-reload

cd /d "%~dp0"

echo ========================================
echo   Semantic Search API - Dev Mode
echo ========================================
echo.

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Start uvicorn with hot-reload
echo Starting API server with hot-reload...
echo API will be available at: http://localhost:8000
echo Docs: http://localhost:8000/docs
echo.

uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
