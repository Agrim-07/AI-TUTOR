@echo off
rem Stop only the processes run.bat started (their PIDs are in data\run_pids.json). Ollama keeps running.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Nothing to stop: run.bat has never been run here.
    exit /b 0
)
".venv\Scripts\python.exe" scripts\launch.py --stop
exit /b %errorlevel%
