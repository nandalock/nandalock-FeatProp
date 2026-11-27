@echo off
setlocal
rem FeatProp 安装：复制到用户目录（无需管理员权限），创建桌面快捷方式。
rem 用法：install.bat [安装目录]   默认 %LOCALAPPDATA%\FeatProp
set "SRC=%~dp0"
set "DEST=%~1"
if "%DEST%"=="" set "DEST=%LOCALAPPDATA%\FeatProp"
echo 安装 FeatProp 0.1.1 到：%DEST%
if exist "%DEST%\python\python.exe" echo 检测到旧版本，将覆盖（数据与参数文件请自行备份 app\featprop\params.yaml）。
robocopy "%SRC%." "%DEST%" /E /NFL /NDL /NJH /NJS /NP /XF install.bat /XD installer >nul
if errorlevel 8 (
  echo [失败] 复制文件出错，请检查磁盘空间与目录权限。
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\FeatProp 特征传播服务.lnk');" ^
  "$s.TargetPath='%DEST%\start_service.bat'; $s.WorkingDirectory='%DEST%'; $s.Description='FeatProp 半自动标注特征传播服务'; $s.Save()"
echo 已创建桌面快捷方式「FeatProp 特征传播服务」。
echo.
echo 下一步：运行 "%DEST%\selftest.bat" 自检，然后双击桌面快捷方式启动服务。
pause
endlocal
