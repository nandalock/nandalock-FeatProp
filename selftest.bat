@echo off
setlocal
rem 自检：用内置测试件跑全部测试，结果写入 selftest_report.txt
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%app"
set "PYTHONUTF8=1"
cd /d "%ROOT%app"
echo 正在自检，约需 10-30 秒……
"%ROOT%python\python.exe" -m pytest -q -p no:cacheprovider tests > "%ROOT%selftest_report.txt" 2>&1
if errorlevel 1 (
  echo [失败] 自检未通过，请把 selftest_report.txt 发给开发人员。
) else (
  echo [通过] 自检通过，可以使用。
)
type "%ROOT%selftest_report.txt" | findstr /r /c:"passed" /c:"failed" /c:"error"
pause
endlocal
