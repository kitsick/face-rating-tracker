@echo off
cd /d "%~dp0"
echo Checking OpenCV (first time takes a minute)...
python -m pip install opencv-python==4.10.0.84 numpy
echo.
if not exist beauty_model.npz (
  echo You have not trained the rating model yet.
  echo Double-click  run_training.bat  first ^(see README.txt Part A^).
  echo.
  pause
  exit /b
)
python rating_tracker.py
echo.
pause
