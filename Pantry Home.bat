@echo off
rem Main launcher: opens the home screen with buttons for everything.
cd /d "%~dp0"
rem Uses .venv in this folder if there is one, otherwise %USERPROFILE%\.venv
set "VENV=%~dp0.venv"
if not exist "%VENV%\Scripts\python.exe" set "VENV=%USERPROFILE%\.venv"
start "" "%VENV%\Scripts\pythonw.exe" home_menu.py
