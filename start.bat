@echo off
setlocal enabledelayedexpansion
echo ======================================================
echo   Starting VEHICLE GUARD AI (VVIT Batch A9)
echo ======================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH.
    exit /b 1
)
where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not on PATH.
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment missing. Run setup.bat first.
    exit /b 1
)
if not exist "frontend\node_modules" (
    echo [ERROR] Frontend dependencies missing. Run setup.bat or "cd frontend && npm install".
    exit /b 1
)

if not exist ".pids" mkdir ".pids"
if not exist "logs" mkdir "logs"

echo [1/5] Checking dependencies and database migrations...
.\.venv\Scripts\python.exe -c "import fastapi, ultralytics, cv2, torch, psutil; from backend.database import init_db; init_db(); print('[OK] Dependencies and SQLite WAL DB verified.')"
if errorlevel 1 (
    echo [ERROR] Dependency or database verification failed. Run setup.bat.
    exit /b 1
)

echo [2/5] Checking model availability...
if not exist "models\yolo11n.pt" (
    echo [INFO] models\yolo11n.pt not found locally; downloading via download_models.py...
    .\.venv\Scripts\python.exe scripts\download_models.py
)

echo [3/5] Checking for port conflicts (8000 and 5173)...
powershell -NoProfile -Command "$c8000 = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue; if ($c8000) { Write-Host '[ERROR] Port 8000 is already in use. Run stop.bat or free port 8000.'; exit 1 }; $c5173 = Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue; if ($c5173) { Write-Host '[ERROR] Port 5173 is already in use. Run stop.bat or free port 5173.'; exit 1 }"
if errorlevel 1 (
    exit /b 1
)

echo [4/5] Launching FastAPI Backend (http://127.0.0.1:8000)...
powershell -NoProfile -Command "$p = Start-Process -FilePath '.venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8000' -RedirectStandardOutput 'logs\backend.stdout.log' -RedirectStandardError 'logs\backend.stderr.log' -WindowStyle Minimized -PassThru; Set-Content -Path '.pids\backend.pid' -Value $p.Id"

echo Waiting for backend health check...
powershell -NoProfile -Command "$ok = $false; for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}; Start-Sleep -Seconds 1 }; if (-not $ok) { Write-Host '[ERROR] Backend failed health check. Check logs\backend.stderr.log'; exit 1 }; Write-Host '[OK] Backend healthy.'"
if errorlevel 1 (
    call stop.bat
    exit /b 1
)

echo [5/5] Launching React + Vite Frontend (http://127.0.0.1:5173)...
powershell -NoProfile -Command "$p = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','cd frontend && npm run dev' -RedirectStandardOutput 'logs\frontend.stdout.log' -RedirectStandardError 'logs\frontend.stderr.log' -WindowStyle Minimized -PassThru; Set-Content -Path '.pids\frontend.pid' -Value $p.Id"

timeout /t 3 /nobreak >nul
echo.
echo ======================================================
echo   VEHICLE GUARD AI is RUNNING
echo   Dashboard URL:  http://127.0.0.1:5173
echo   Backend Docs:   http://127.0.0.1:8000/docs
echo   Stop Command:   stop.bat
echo ======================================================
start "" "http://127.0.0.1:5173"
endlocal
