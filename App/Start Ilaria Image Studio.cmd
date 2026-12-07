@echo off
cd /d "%~dp0"
if exist "runtime\pythonw.exe" (
    start "" "runtime\pythonw.exe" "%~dp0studio.py" %*
    exit /b 0
)
if exist ".venv\Scripts\pythonw.exe" goto launch
if exist "..\..\Ilaria Audio Upcaler\App\.venv\Scripts\pythonw.exe" (
    start "" "..\..\Ilaria Audio Upcaler\App\.venv\Scripts\pythonw.exe" "%~dp0studio.py" %*
    exit /b 0
)
call Setup.cmd
if errorlevel 1 exit /b 1
:launch
start "" ".venv\Scripts\pythonw.exe" "%~dp0studio.py" %*
