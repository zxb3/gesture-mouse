@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run 01_setup_windows.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_client.py %*
if errorlevel 1 (
    echo Camera startup failed. Check README.md or try: 02_start_camera.cmd --camera 1
    pause
)
