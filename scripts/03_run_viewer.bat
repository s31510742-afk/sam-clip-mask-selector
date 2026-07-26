@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT=%%~fI"

call "%SCRIPT_DIR%config.bat"
cd /d "%ROOT%"

where python >nul 2>&1
if errorlevel 1 (
    echo.
    echo Python could not be found.
    echo Please open Anaconda Prompt and activate your environment first.
    echo Example:
    echo   conda activate sam-clip-selector
    echo.
    echo Press any key to continue...
    pause >nul
    exit /b 1
)

echo ========================================
echo Launching SAM + CLIP Viewer
echo Input image: %IMAGE%
echo ========================================
echo.

python src\sam_viewer.py "%IMAGE%" --mode %RESULT_MODE% --use-clip-index

if errorlevel 1 (
    echo.
    echo Viewer failed to launch.
    echo.
    echo Press any key to continue...
    pause >nul
    exit /b 1
)

echo.
echo Viewer closed.
echo.
echo Press any key to continue...
pause >nul
exit /b 0
