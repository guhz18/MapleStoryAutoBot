@echo off
title MapleStoryAutoBot
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_panel.ps1" %*
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0
echo.
echo The launcher exited with code %RC%.
pause
exit /b %RC%
exit /b 0
