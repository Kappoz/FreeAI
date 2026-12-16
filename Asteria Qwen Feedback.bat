@echo off
title Asteria Qwen Feedback
cd /d "%~dp0"
echo Starting Asteria Qwen feedback from %CD%
if not exist .venv\Scripts\python.exe (
  echo Run Train and Export Model.bat once first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import torch, transformers, accelerate; print('Python, PyTorch, Transformers, and Accelerate are ready.')"
if errorlevel 1 (
  echo Qwen dependencies are missing. Run Generate Qwen Teacher Data.bat once first.
  pause
  exit /b 1
)
echo Stop Faculae training before a feedback round so the saved checkpoint is stable.
echo Qwen runs locally and selects a device that has enough free memory.
echo The first run may download several GB to D:\AsteriaQwenCache.
.venv\Scripts\python.exe -u qwen_feedback.py
echo.
echo Qwen feedback finished with exit code %ERRORLEVEL%.
pause
