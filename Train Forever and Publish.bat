@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run Train and Export Model.bat once first to install Python packages and create a model.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import torch" >nul 2>&1
if errorlevel 1 (
  echo PyTorch is missing. Run Train and Export Model.bat first.
  pause
  exit /b 1
)
echo Asteria 1-Pleiades will resume continuous training.
echo It saves a local checkpoint every 1,000 steps,
echo and publish model weights plus validation benchmark every 20,000 steps.
echo Press Ctrl+C in this window to save and publish once, then stop.
.venv\Scripts\python.exe app.py train-forever
pause
