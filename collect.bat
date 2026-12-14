@echo off
cd /d "%~dp0"
set /p LABEL=Enter gesture/letter label (e.g. A, B, HELLO): 
if "%LABEL%"=="" exit /b 0
".venv\Scripts\python.exe" collect_data.py --label "%LABEL%" --samples 150
pause
