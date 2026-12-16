@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Asteria's Python environment...
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" -c "import transformers, accelerate" >nul 2>&1
if errorlevel 1 (
    echo Installing the optional local Qwen tools...
    ".venv\Scripts\python.exe" -m pip install transformers accelerate
    if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" qwen_teacher.py --count 50
if errorlevel 1 goto failed
echo.
echo Qwen candidates are ready in data\qwen3-teacher-candidates.txt.
echo Review them and copy approved examples to data\qwen3-teacher-approved.txt before training.
pause
exit /b 0

:failed
echo.
echo Qwen setup or generation failed. Read the error above, then try again.
pause
exit /b 1
