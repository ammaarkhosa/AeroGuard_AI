@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto dependencies
if exist ".tools\python312\python.exe" (
  ".tools\python312\python.exe" -m venv ".venv"
) else (
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv ".venv"
  ) else (
    py -3.12 -m venv ".venv"
  )
)
if errorlevel 1 goto failed
:dependencies
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 'Python 3.12 required')"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
echo Environment ready. Use run.bat. For historical pages, run .venv\Scripts\python -m scripts.download_data.
exit /b 0
:failed
echo Setup failed. Check the error above and install Python 3.12 if needed. 1>&2
exit /b 1
