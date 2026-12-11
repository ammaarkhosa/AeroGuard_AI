@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first. 1>&2
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py %*
exit /b %errorlevel%
