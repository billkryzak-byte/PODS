@echo off
cd /d "%~dp0"

REM Probe by actually RUNNING python, not just 'where python': on a machine
REM with no Python installed, Windows 10/11 still ships an App Execution
REM Alias stub at %LOCALAPPDATA%\Microsoft\WindowsApps\python.exe that
REM 'where' happily finds, but running it exits 9009 (or opens the Store).
python -V >nul 2>nul
if errorlevel 1 (
    echo Python wasn't found on your PATH. Install Python 3.11-3.14 from
    echo https://www.python.org/downloads/ and run this again.
    echo ^(During install, make sure "Add python.exe to PATH" is checked.^)
    pause
    exit /b 1
)

if "%~1"=="min" goto :run
REM Relaunch this same script minimized -- the installer itself is a GUI
REM window; the console behind it is just plumbing, no reason for it to
REM sit in front. Checking Python above first (in this, the still-visible
REM window) means a missing-Python error is never hidden behind a
REM minimized window the operator has to go find.
start "" /min cmd /c "%~f0" min
exit /b

:run
python tools\install_gui.py
if errorlevel 1 (
    echo.
    echo The installer failed to start -- details above. This window stayed
    echo open so the error isn't lost; look for it minimized in the taskbar.
    pause
)
