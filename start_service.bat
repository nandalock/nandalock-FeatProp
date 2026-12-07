@echo off
setlocal
rem SemiFace 半自动面标注服务启动脚本。用法：start_service.bat [端口] [监听地址]
set "ROOT=%~dp0"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8765"
set "HOST=%~2"
if "%HOST%"=="" set "HOST=127.0.0.1"
set "PYTHONPATH=%ROOT%app"
set "PYTHONUTF8=1"
title SemiFace 半自动面标注服务 %HOST%:%PORT%
echo 正在启动 SemiFace 服务：http://%HOST%:%PORT%
echo 接口文档：http://%HOST%:%PORT%/docs
echo 关闭本窗口即停止服务。
"%ROOT%python\python.exe" -m uvicorn semiface.service:app --host %HOST% --port %PORT%
if errorlevel 1 (
  echo.
  echo 服务启动失败。常见原因：端口 %PORT% 已被占用，可改用其他端口，例如 start_service.bat 8766
  pause
)
endlocal
