@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PY=%~dp0..\.venv_autolabel\Scripts\python.exe"
if not exist "%PY%" (
  echo Run install.ps1 first.
  pause
  exit /b 1
)
"%PY%" -X utf8 -u "%~dp0app.py" --open %*
if errorlevel 1 pause
