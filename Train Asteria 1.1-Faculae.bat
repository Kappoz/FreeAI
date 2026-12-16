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
echo Asteria 1.1-Faculae will expand in place to about 8.06M parameters.
echo Its saved layers and step count are preserved; Pleiades stays unchanged.
echo The old checkpoint is archived; the optimizer starts fresh for the deeper network.
echo Expect each training step and web reply to take longer than before.
echo Each model saves every 1,000 steps and publishes every 20,000 steps.
echo Qwen checks Asteria every 20,000 steps, adds clean corrections, then training continues.
echo Both training windows share your GPU, so each may train more slowly.
.venv\Scripts\python.exe app.py train-faculae
pause
