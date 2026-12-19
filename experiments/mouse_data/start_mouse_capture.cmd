@echo off
setlocal
cd /d "%~dp0"
if not exist ".capture-venv\Scripts\python.exe" (
  python -m venv .capture-venv
  if errorlevel 1 goto failed
)
".capture-venv\Scripts\python.exe" -c "import mediapipe, cv2, numpy; assert mediapipe.__version__ == '0.10.35'" >nul 2>&1
if errorlevel 1 (
  ".capture-venv\Scripts\python.exe" -m pip install -r requirements-mouse-data.txt
  if errorlevel 1 goto failed
)
".capture-venv\Scripts\python.exe" record_mouse.py --person me %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or recording failed. See the message above and MOUSE_CAPTURE_QUICKSTART.md.
pause
exit /b 1
