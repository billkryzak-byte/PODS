@echo off
setlocal
echo.
echo   Uninstall PODS - ProPixel Optical Detection System
echo.
echo   This removes the program, its Python environment, and its shortcuts.
echo.
echo   YOUR CAPTURED DATA LIVES IN THIS FOLDER TOO and will go with it:
echo     app\AutoCollect   (raw recordings pulled off the Dwarf)
echo     app\LiveDetect    (detected clips, one folder per run)
echo     app\skydb_local   (your AI label database)
echo     app\exports       (training archives)
echo.
echo   Copy anything you want to keep OUT of this folder first.
echo.
set /p CONFIRM=Type YES to uninstall:
if /I "%CONFIRM%" NEQ "YES" (
    echo Cancelled - nothing was removed.
    pause
    exit /b
)

REM Keep this list in step with create_shortcuts() in tools\install_gui.py.
REM It previously missed Video Analyzer, which left a dead shortcut behind
REM pointing at a folder that no longer existed.
set "SM=%APPDATA%\Microsoft\Windows\Start Menu\Programs"
for %%L in ("PODS" "Clip Vault" "Video Analyzer") do (
    del "%USERPROFILE%\Desktop\%%~L.lnk" 2>nul
    del "%SM%\%%~L.lnk" 2>nul
)

REM cd out of the folder before deleting it -- a directory can't be removed
REM while it is the working directory of the running shell.
set "INSTALL_DIR=%~dp0"
cd /d "%TEMP%"
rd /s /q "%INSTALL_DIR%"

echo.
echo PODS has been uninstalled.
pause
