@echo off
cd /d "%~dp0"
echo G1 LIVE MODE - local PC address 192.168.123.99
echo Close the previous mock dashboard before starting this window.
echo Opens the dashboard. Camera and gestures require operator input.
".pixi\envs\default\python.exe" preflight.py --require-local-ip --output "runs\live_preflight.json"
if errorlevel 1 (
    echo Local preflight failed. Live DDS was not started. Check runs\live_preflight.json.
    pause
    exit /b 1
)
".pixi\envs\default\python.exe" desk.py --mode live --interface-address 192.168.123.99 --open
if errorlevel 1 pause
