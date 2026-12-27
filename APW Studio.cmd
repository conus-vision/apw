@echo off
setlocal
cd /d "%~dp0"
python -B -m studio
if errorlevel 1 pause
