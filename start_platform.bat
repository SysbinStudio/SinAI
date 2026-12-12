@echo off
chcp 65001 >nul
title SinAI 开放平台启动器
cd /d "%~dp0"

echo ============================================
echo   SinAI 开放平台 - 一键启动
echo ============================================
echo.

set "PY=C:\Users\Administrator\.workbuddy\binaries\python\versions\3.13.12\python.exe"
set "PHP=C:\Users\Administrator\AppData\Local\Microsoft\WinGet\Packages\PHP.PHP.8.4_Microsoft.Winget.Source_8wekyb3d8bbwe\php.exe"
set "TOKEN=F7VE1IA-apdDUgAS_ywmxy87qzli_VgL"

if not exist "%PY%" (
  echo [错误] 找不到 Python：%PY%
  echo 请把 start_platform.bat 里的 PY 改成你的 python.exe 路径。
  pause & exit /b 1
)
if not exist "%PHP%" (
  echo [警告] 找不到 PHP：%PHP%
  echo 文档后台需要 PHP 8.x；请安装后把 PHP 变量改成实际路径。
  echo 本脚本仍会启动 API 服务，但文档页会提示文档服务不可用。
)

echo [1/2] 启动 API 服务 (http://127.0.0.1:8765) ...
start "SinAI-API" "%PY%" -u api_server.py --model checkpoints/chat_balanced.npz --port 8765 --token "%TOKEN%"

echo [2/2] 导入内置文档种子（已有内容会跳过，不覆盖在线修改）...
if exist "%PHP%" (
  "%PHP%" "%~dp0docs-php\seed.php"
  echo     启动文档服务 (http://127.0.0.1:8001) ...
  start "SinAI-DocsPHP" "%PHP%" -S 127.0.0.1:8001 -t "%~dp0docs-php"
)

echo.
echo 两个服务已在新窗口启动。等待几秒后在浏览器打开：
echo   http://127.0.0.1:8765/console
echo.
echo 说明：
echo   - 控制台登录用用户名+密码，第一个注册的用户是管理员
echo   - 管理员可在「接口文档」页在线新增/编辑/删除文档
echo   - 文档存于 docs-php/data/pages\*.md，历史版本在 docs-php\data\history\
echo   - 关闭对应窗口即可停止服务
echo.
pause
