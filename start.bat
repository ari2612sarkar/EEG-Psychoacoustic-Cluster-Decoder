@echo off
REM One-command start (Windows): creates a virtual environment, installs the backend and serves the
REM app (API + prebuilt frontend) on http://localhost:8000
cd /d "%~dp0backend"
if not exist .venv (
  echo Creating virtual environment in backend\.venv ...
  python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
)
if "%PORT%"=="" set PORT=8000
echo Starting on http://localhost:%PORT%
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
