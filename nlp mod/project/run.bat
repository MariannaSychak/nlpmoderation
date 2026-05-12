@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

rem Avoid OpenBLAS/MKL thread explosions on Windows
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

if not exist ".venv\Scripts\python.exe" (
  echo Creating venv...
  python -m venv .venv
  if errorlevel 1 goto :fail
)

echo Installing/updating dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :fail

echo Starting server on http://127.0.0.1:8000
".venv\Scripts\python.exe" -m app.main
goto :eof

:fail
echo Failed to start. Ensure Python is installed and on PATH.
exit /b 1

