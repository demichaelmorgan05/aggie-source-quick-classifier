@echo off
cd /d "%~dp0"
rem Uses .venv in this folder if there is one, otherwise %USERPROFILE%\.venv
set "VENV=%~dp0.venv"
if not exist "%VENV%\Scripts\python.exe" set "VENV=%USERPROFILE%\.venv"

:MENU
cls
echo ==========================================
echo        FOOD PANTRY AI TRAINING
echo ==========================================
echo.
echo 1. Capture Training Images
echo 2. Train old MobileNet model (optional, CLIP needs no training)
echo 3. Check CLIP accuracy on your photos
echo 4. Exit
echo.

set /p choice="Choose an option: "

if "%choice%"=="1" goto CAPTURE
if "%choice%"=="2" goto TRAIN
if "%choice%"=="3" goto EVAL
if "%choice%"=="4" goto END

goto MENU

:CAPTURE
cls
echo Starting training image capture...
echo.
"%VENV%\Scripts\python.exe" capture_training_images.py
pause
goto MENU

:TRAIN
cls
echo Training pantry classifier...
echo.
"%VENV%\Scripts\python.exe" train_classifier.py --data data/train --epochs 10 --out models/pantry_classifier.pt
echo.
echo Training finished.
pause
goto MENU

:EVAL
cls
echo Checking how well CLIP identifies your labelled photos...
echo.
"%VENV%\Scripts\python.exe" evaluate_clip.py
echo.
echo Stricter check (hides near-duplicate frames):
"%VENV%\Scripts\python.exe" evaluate_clip.py --skip-neighbors 3
pause
goto MENU

:END
exit