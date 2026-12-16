@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run Train and Export Model.bat once first to install Python packages.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import torch" >nul 2>&1
if errorlevel 1 (
  echo PyTorch is missing. Run Train and Export Model.bat first.
  pause
  exit /b 1
)
echo Asteria 1.1-Faculae will train as a separate 1.04M-parameter model.
echo Pleiades and its checkpoint remain separate and unchanged.
echo Each model saves every 1,000 steps and publishes every 20,000 steps.
echo Both training windows share your GPU, so each may train more slowly.
.venv\Scripts\python.exe app.py train-faculae
pause
