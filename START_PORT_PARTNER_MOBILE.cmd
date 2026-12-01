@echo off
cd /d "%~dp0gesture_lab"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0gesture_lab\start_port_demo.ps1" -Mode Trial -MotionBackend Builtin -EnableLocomotion -SkipSensorPassword -Port 0 -ToolPort 0
if errorlevel 1 pause
