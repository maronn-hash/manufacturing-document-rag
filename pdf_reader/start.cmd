@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
python -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
if errorlevel 1 goto use_py
python -B app.py %*
goto finished
:use_py
py -3 -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
if errorlevel 1 goto no_python
py -3 -B app.py %*
goto finished
:no_python
echo Python 3.10 or later is required. Install Python, then run start.cmd again.
pause
exit /b 1
:finished
if errorlevel 1 pause
endlocal
