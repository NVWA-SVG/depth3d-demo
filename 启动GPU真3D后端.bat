@echo off
chcp 65001 >nul
title Depth3D GPU Backend
cd /d "%~dp0"
set "PY=d:\AI\ComfyUI\.venv\Scripts\python.exe"
if not exist "%PY%" (echo [ERROR] Python venv not found at %PY% & pause & exit /b 1)
echo Starting Depth3D GPU True-3D Backend on http://127.0.0.1:7865 ...
"%PY%" server\gpu_server.py
pause