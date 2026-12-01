@echo off
cd /d "%~dp0"
".pixi\envs\default\python.exe" desk.py --open
if errorlevel 1 pause
