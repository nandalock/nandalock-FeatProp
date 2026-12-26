@echo off
powershell.exe -NoProfile -File "%~dp0Publish-PowerCAM.ps1"
set "result=%errorlevel%"
if not "%result%"=="0" echo PowerCAM build failed.
pause
exit /b %result%
