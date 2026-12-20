@echo off
rem Solana Trench Bot launcher.
rem   [1/4] Python 3.13 present
rem   [2/4] .venv healthy (rebuilt if broken or copied from another folder)
rem   [3/4] requirements installed (only when requirements.txt changed)
rem   [4/4] Ollama reachable (optional: AI tier C is skipped when it is not)
rem Then: python main.py %*   (e.g. run_trench_bot.bat --single-process)
setlocal EnableExtensions
cd /d "%~dp0"
set "HERE=%~dp0"
set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "PIP_LOG=%~dp0.venv\pip-install.log"
set "FIND_EXE=%SystemRoot%\System32\find.exe"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

rem --- [1/4] Python 3.13 ----------------------------------------------------------
set "PY_CMD="
py -3.13 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.13"
if not defined PY_CMD python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)" >nul 2>&1 && set "PY_CMD=python"
if not defined PY_CMD (
    echo [ERROR] Python 3.13 was not found. Install it from https://www.python.org/downloads/
    goto :fail
)
echo [1/4] Using %PY_CMD%.

rem --- [2/4] virtual environment ----------------------------------------------------
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys" >nul 2>&1 || (
        echo [2/4] The existing .venv is broken; rebuilding it...
        rmdir /s /q "%VENV_DIR%"
    )
)
if exist "%VENV_DIR%\Scripts\activate.bat" (
    "%FIND_EXE%" /i "VIRTUAL_ENV=%VENV_DIR%" "%VENV_DIR%\Scripts\activate.bat" <nul >nul 2>&1 || (
        echo [2/4] .venv was created in another folder; rebuilding it here...
        rmdir /s /q "%VENV_DIR%"
    )
)
if not exist "%VENV_PY%" (
    echo [2/4] Creating .venv ...
    %PY_CMD% -m venv "%VENV_DIR%" || goto :fail
)
echo [2/4] .venv ready.

rem --- [3/4] requirements (hash-gated) ------------------------------------------------
set "REQ_HASH="
set "OLD_HASH="
"%VENV_PY%" -c "import hashlib, pathlib; pathlib.Path('.venv', '.requirements.new').write_text(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())"
if exist "%VENV_DIR%\.requirements.new" set /p REQ_HASH=<"%VENV_DIR%\.requirements.new"
if exist "%VENV_DIR%\.requirements.sha256" set /p OLD_HASH=<"%VENV_DIR%\.requirements.sha256"
if "%REQ_HASH%"=="%OLD_HASH%" (
    echo [3/4] Requirements unchanged.
    del "%VENV_DIR%\.requirements.new" >nul 2>&1
    goto :reqs_ok
)
echo [3/4] Installing requirements ...
"%VENV_PY%" -m pip install --upgrade pip --quiet >"%PIP_LOG%" 2>&1
"%VENV_PY%" -m pip install -r "%HERE%requirements.txt" --quiet >>"%PIP_LOG%" 2>&1
if errorlevel 1 (
    echo [ERROR] pip install failed. Last lines of .venv\pip-install.log:
    powershell -NoProfile -Command "Get-Content -LiteralPath '%PIP_LOG%' -Tail 15" <nul
    goto :fail
)
move /y "%VENV_DIR%\.requirements.new" "%VENV_DIR%\.requirements.sha256" >nul
:reqs_ok

rem --- [4/4] Ollama (optional) --------------------------------------------------------
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" <nul >nul 2>&1
if errorlevel 1 (
    echo [4/4] Ollama is not running; local AI tier C will be skipped. Start it with "ollama serve" if wanted.
) else (
    echo [4/4] Ollama reachable.
)

if not exist "%HERE%.env" (
    echo [WARN] No .env found. Copy .env.example to .env and add at least HELIUS_API_KEY.
)

"%VENV_PY%" "%HERE%main.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" goto :fail
exit /b 0

:fail
echo.
echo [FAILED] See the messages above.
pause
exit /b 1
