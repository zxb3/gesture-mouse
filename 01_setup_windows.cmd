@echo off
setlocal
cd /d "%~dp0"
py -3.13 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3.13 setup_client.py
    goto finished
)
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3.12 setup_client.py
    goto finished
)
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3.11 setup_client.py
    goto finished
)
python setup_client.py
:finished
if errorlevel 1 echo Setup failed. Install 64-bit Python 3.11-3.13 and check the messages above.
pause
