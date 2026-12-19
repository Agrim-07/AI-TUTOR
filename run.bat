@echo off
rem Start the tutor: web app, plus the Telegram bot if TELEGRAM_BOT_TOKEN is set in .env.
rem   run.bat              normal start (tier from .env)
rem   run.bat --demo       fresh, empty demo database for recording (data\demo\<time>\)
rem   run.bat --tier small --pull --no-bot --no-browser   (see scripts\launch.py)
rem First run creates .venv inside this folder and installs requirements there. Nothing is installed
rem outside the project: if Ollama or a model is missing, the exact command to run is printed.
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto launch

echo Creating the project virtual environment in .venv ...
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
%PY% -m venv .venv
if errorlevel 1 goto nopython
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt -e .
if errorlevel 1 (
    echo Installing the requirements failed; see the messages above.
    exit /b 1
)

:launch
".venv\Scripts\python.exe" scripts\launch.py %*
exit /b %errorlevel%

:nopython
echo Python 3.11 or newer is needed: https://www.python.org/downloads/
exit /b 1
