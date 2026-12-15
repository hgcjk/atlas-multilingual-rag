@echo off
chcp 65001 >nul
cd /d "%~dp0frontend"
where npm >nul 2>nul || (echo Node.js is not installed. Install the LTS version from https://nodejs.org and run this again. & pause & exit /b 1)
if not exist node_modules (
  echo Installing frontend dependencies...
  call npm install --no-audit --no-fund || (pause & exit /b 1)
)
echo Atlas frontend: http://localhost:5173  ^(API must be running on port 8000^)
call npm run dev -- --open
pause
