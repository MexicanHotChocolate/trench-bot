@echo off
rem Double-click me to record pump.fun for 24 hours, at most 20 GB of internet. stop_recording.bat stops it.
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m tools.record %*
pause
