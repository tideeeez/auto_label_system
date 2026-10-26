@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PY=%~dp0..\.venv_autolabel\Scripts\python.exe"
if not exist "%PY%" (
  echo Run install.ps1 first.
  exit /b 1
)
"%PY%" -X utf8 -u "%~dp0run_pipeline.py" %*
exit /b %errorlevel%
