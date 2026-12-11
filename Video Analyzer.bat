@echo off
cd /d "%~dp0app"
call "%~dp0.venv\Scripts\activate.bat"
"%~dp0.venv\Scripts\python.exe" video_analyzer.py
