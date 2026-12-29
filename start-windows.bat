@echo off
title JudgeStress
cd /d "%~dp0"
py -3 -c "" >nul 2>nul
if not errorlevel 1 goto launcher
python -c "" >nul 2>nul
if not errorlevel 1 goto python
echo Python was not found. Install Python 3.10 or later from https://www.python.org/downloads/
echo In the installer, tick "Add python.exe to PATH". Then open this file again.
goto failed

:launcher
py -3 scripts\start.py
if errorlevel 1 goto failed
exit /b 0

:python
python scripts\start.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
pause
exit /b 1
