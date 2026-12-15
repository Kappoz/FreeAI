@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Preparing FreeAI's local environment...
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
    echo Installing PyTorch with CUDA support for NVIDIA GPUs...
    .venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
    if errorlevel 1 (
      echo GPU install did not work; installing the CPU version instead...
      .venv\Scripts\python.exe -m pip install torch
      if errorlevel 1 (
        pause
        exit /b 1
      )
    )
  )
)
if not exist data\freeai-model.pt (
  echo Training your first small model. On CPU this can take a few minutes.
  .venv\Scripts\python.exe app.py train
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
start "FreeAI Website" https://kappoz.github.io/FreeAI/
.venv\Scripts\python.exe app.py web
pause
