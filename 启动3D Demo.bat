@echo off
chcp 65001 >nul
title Depth3D Demo
cd /d "%~dp0"
where node >nul 2>nul || (echo [ERROR] Node.js not found. Install from https://nodejs.org & pause & exit /b 1)
if not exist node_modules (echo Installing dependencies... & call npm install || (pause & exit /b 1))
if exist "d:\AI\ComfyUI\.venv\Scripts\python.exe" (
  echo Starting local RTX GPU True-3D backend on port 7865...
  start "Depth3D GPU Backend" /min "d:\AI\ComfyUI\.venv\Scripts\python.exe" server\gpu_server.py
)
echo Starting Depth3D Demo at http://localhost:5173  (close this window to stop)
call npm run dev -- --port 5173 --open
pause