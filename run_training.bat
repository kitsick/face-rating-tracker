@echo off
cd /d "%~dp0"
python -m pip install opencv-python==4.10.0.84 numpy
echo.
echo Drag the unzipped SCUT-FBP5500 FOLDER into this window and press Enter.
echo (or type its full path, e.g.  C:\Users\Hp\Downloads\SCUT-FBP5500_v2 )
set /p DATA=Folder: 
set "DATA=%DATA:"=%"
if "%DATA:~-1%"=="\" set "DATA=%DATA:~0,-1%"
echo.
echo Training... this takes a few minutes. Do not close this window.
python train_rating.py --scut "%DATA%"
echo.
pause
