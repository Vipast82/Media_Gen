@echo off
rem Double-click starter for install.ps1 (Windows does not run .ps1 files by itself). Options are passed on: install.bat -Lan
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set CODE=%ERRORLEVEL%
pause
exit /b %CODE%
