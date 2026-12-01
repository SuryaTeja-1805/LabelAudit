@echo off
cd /d "%~dp0"
python -c "import numpy" >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.12 or newer and run: python -m pip install -r requirements.txt
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8794/ after the server starts.
echo Keep this window open while using LabelAudit.
python app.py --port 8794
pause
