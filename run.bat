@echo off
if not exist .venv\Scripts\python.exe (
  echo Environment not found. Run install.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py
pause
