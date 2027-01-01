@echo off
rem Double-click me and the recording stops nicely: it saves everything first.
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m tools.record --stop
pause
