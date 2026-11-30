@echo off
title MotionAugment AI Launcher
echo ===================================================
echo       Starting MotionAugment AI Platform
echo ===================================================
echo.

echo [1/2] Starting Backend Server (FastAPI on Port 8000)...
start "MotionAugment Backend" cmd /k "cd /d "%~dp0backend" && python -m uvicorn app.main:app --reload --port 8000"

timeout /t 2 /nobreak >nul

echo [2/2] Starting Frontend UI (Vite on Port 5173)...
start "MotionAugment Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo ===================================================
echo Backend API : http://localhost:8000/docs
echo Frontend UI : http://localhost:5173
echo ===================================================
echo.
pause

