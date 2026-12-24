@echo off

echo C-ML Build System
echo ==================
echo.

where powershell >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Error: PowerShell not found
    echo Please install PowerShell or use build.ps1 directly
    exit /b 1
)

powershell -ExecutionPolicy Bypass -File "%~dp0build.ps1" %*
