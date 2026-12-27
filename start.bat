@echo off
rem Double-click me. The rest is in start.py.
setlocal
cd /d "%~dp0"
set "PY="
py -3.13 -c "" >nul 2>&1 && set "PY=py -3.13"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Python is missing. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)
%PY% start.py %*
if errorlevel 1 pause
