@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem Edit PY below if your Python with NumPy lives somewhere else.
set "PY=C:\Users\Administrator\.workbuddy\binaries\python\versions\3.13.12\python.exe"
if not exist "%PY%" (
  echo Python not found: %PY%
  echo Please edit the PY line in this file.
  pause
  exit /b 1
)

echo Starting SinAI chat window...
"%PY%" chat_window.py --model checkpoints/chat_balanced.npz
pause
