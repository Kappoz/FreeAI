@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Run Train and Export Model.bat first.
  pause
  exit /b 1
)
echo This creates a separate instruction-tuned candidate and keeps Pleiades unchanged.
echo Close the continuous training window first so both jobs do not compete for your GPU.
pause
.venv\Scripts\python.exe app.py finetune
if errorlevel 1 (
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py export-instruct
if errorlevel 1 (
  pause
  exit /b 1
)
echo Candidate weights exported to api\models\asteria-1-instruct.bin.
echo Compare it with /model 1 and /model 2 in local chat before publishing it.
pause
