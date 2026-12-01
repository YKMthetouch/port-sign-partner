@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_port_demo.ps1" -Mode Mock -MotionBackend Builtin
if errorlevel 1 pause
