@echo off
rem Lint and run the full test suite. Every model and network call is mocked: no Ollama, AWS or
rem Telegram is needed, and nothing leaves this machine.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run run.bat once first, to create .venv.
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -q -r requirements-dev.txt
".venv\Scripts\python.exe" -m ruff check src tests scripts
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pytest -q
exit /b %errorlevel%
