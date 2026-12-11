@echo off
setlocal enabledelayedexpansion
set "ROOT=%~dp0"
set "LOG=%ROOT%pods_launch_debug.log"

> "%LOG%" echo ==== PODS debug launch %DATE% %TIME% ====
>>"%LOG%" echo ROOT=%ROOT%

cd /d "%ROOT%app"
if errorlevel 1 (
    >>"%LOG%" echo ERROR: cannot cd to "%ROOT%app"  ^(drive not ready / path missing^)
    goto :report
)
>>"%LOG%" echo CWD=%CD%

if not exist "%ROOT%.venv\Scripts\python.exe" (
    >>"%LOG%" echo ERROR: missing "%ROOT%.venv\Scripts\python.exe"
    goto :report
)
if not exist "%ROOT%app\pods_launch.py" (
    >>"%LOG%" echo ERROR: missing "%ROOT%app\pods_launch.py"
    goto :report
)

>>"%LOG%" echo --- python version ---
"%ROOT%.venv\Scripts\python.exe" -V >>"%LOG%" 2>&1

call "%ROOT%.venv\Scripts\activate.bat"
>>"%LOG%" echo --- launching pods_launch.py ---
"%ROOT%.venv\Scripts\python.exe" -X faulthandler pods_launch.py >>"%LOG%" 2>&1
>>"%LOG%" echo ---- python exit code: %ERRORLEVEL% ----

:report
echo.
type "%LOG%"
echo.
echo Log saved to: %LOG%
echo.
pause
