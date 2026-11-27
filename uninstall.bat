@echo off
setlocal
rem FeatProp 卸载：删除桌面快捷方式与安装目录。
set "DEST=%~dp0"
if "%DEST:~-1%"=="\" set "DEST=%DEST:~0,-1%"
if /i not "%~1"=="--run" (
  copy /y "%~f0" "%TEMP%\featprop_uninstall.bat" >nul
  "%TEMP%\featprop_uninstall.bat" --run "%DEST%"
  exit /b
)
set "DEST=%~2"
choice /m "确定要卸载 FeatProp（%DEST%）吗"
if errorlevel 2 exit /b
del "%USERPROFILE%\Desktop\FeatProp 特征传播服务.lnk" >nul 2>&1
powershell -NoProfile -Command "Remove-Item ([Environment]::GetFolderPath('Desktop')+'\FeatProp 特征传播服务.lnk') -ErrorAction SilentlyContinue"
rmdir /s /q "%DEST%"
echo 已卸载。
pause
