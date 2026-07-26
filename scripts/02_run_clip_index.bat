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
echo Building CLIP feature index
echo Input image: %IMAGE%
echo ========================================
echo.

python src\clip_build_index.py "%IMAGE%" --mode %RESULT_MODE%

if errorlevel 1 (
    echo.
    echo CLIP index generation failed.
    echo.
    echo Press any key to continue...
    pause >nul
    exit /b 1
)

echo.
echo CLIP index generation finished successfully.
echo.
echo Press any key to continue...
pause >nul
exit /b 0
