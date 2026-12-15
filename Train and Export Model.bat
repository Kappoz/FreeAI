@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv
  if errorlevel 1 (
    echo Python 3 is required. Install Python 3.12 or later.
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  pause
  exit /b 1
)
nvidia-smi >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -c "import torch" >nul 2>&1
  if errorlevel 1 .venv\Scripts\python.exe -m pip install torch
) else (
  .venv\Scripts\python.exe -c "import torch; import sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
  if errorlevel 1 (
    echo Installing PyTorch CUDA for your NVIDIA GPU. The download is about 2 GB.
    .venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
    if errorlevel 1 (
      echo GPU install failed; using the slower CPU version.
      .venv\Scripts\python.exe -m pip install torch
      if errorlevel 1 (
        pause
        exit /b 1
      )
    )
  )
)
.venv\Scripts\python.exe app.py train
if errorlevel 1 (
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py export
if errorlevel 1 (
  pause
  exit /b 1
)
echo Updated api\model.bin for Vercel. Commit and push this file to publish new weights.
echo Your local training checkpoint is in data\freeai-model.pt.
pause
