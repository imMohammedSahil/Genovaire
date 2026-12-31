@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo Starting Genovaire Backend (http://0.0.0.0:8000)...
start "Genovaire Backend" cmd /k ""%PY%" -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"

echo Starting Genovaire Frontend (LAN + Mobile Ready)...
start "Genovaire v2 Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev -- --port 5175 --strictPort"

echo.
echo ============================================================
echo  PC URL:    http://localhost:5175
for /f "usebackq delims=" %%I in (`"%PY%" -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); print(s.getsockname()[0]); s.close()"`) do (
    echo  PHONE URL: http://%%I:5175
)
echo  (Make sure phone and PC are on the same Wi-Fi / Hotspot)
echo ============================================================
echo.

timeout /t 3 /nobreak >nul
start "" "http://localhost:5175"
pause
