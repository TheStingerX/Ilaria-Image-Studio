@echo off
cd /d "%~dp0"
if exist "runtime\pythonw.exe" (
    start "" "runtime\pythonw.exe" "%~dp0studio.py"
    exit /b
)
if not exist ".venv\Scripts\pythonw.exe" call Setup.cmd
if errorlevel 1 exit /b 1
start "" ".venv\Scripts\pythonw.exe" "%~dp0studio.py"
