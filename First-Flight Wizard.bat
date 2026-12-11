@echo off
cd /d "%~dp0app"
call "%~dp0.venv\Scripts\activate.bat"
"%~dp0.venv\Scripts\python.exe" first_flight_wizard.py
