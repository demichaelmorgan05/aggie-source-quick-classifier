@echo off
cd /d "%~dp0"
rem Uses .venv in this folder if there is one, otherwise %USERPROFILE%\.venv
set "VENV=%~dp0.venv"
if not exist "%VENV%\Scripts\python.exe" set "VENV=%USERPROFILE%\.venv"

"%VENV%\Scripts\python.exe" app.py ^
 --workbook pantry_counts.xlsx ^
 --yolo models\pantry_world.pt ^
 --classifier auto ^
 --no-debug-overlay

pause