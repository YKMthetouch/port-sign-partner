@echo off
cd /d "%~dp0"
if "%~1"=="" (
    echo Select the actual hardware profile before connecting:
    echo start_live_dimos_desk.cmd g1_29_arms14
    echo or: start_live_dimos_desk.cmd g1_23_arms10
    echo This launcher starts read-only arms. Use the onsite procedure for a trained-motion trial.
    pause
    exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_port_demo.ps1" -Mode ReadOnly -ArmProfile "%~1"
if errorlevel 1 pause
