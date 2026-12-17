@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run this from your Asteria project after training setup.
  pause
  exit /b 1
)
.venv\Scripts\python.exe configure_discord_webhook.py
pause
