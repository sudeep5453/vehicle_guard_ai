@echo off
setlocal enabledelayedexpansion
echo Stopping VEHICLE GUARD AI project processes...

if exist ".pids\backend.pid" (
    set "BPID="
    set /p BPID=<".pids\backend.pid"
    if not "!BPID!"=="" (
        taskkill /PID !BPID! /T /F >nul 2>&1
    )
    del /Q ".pids\backend.pid" >nul 2>&1
    echo [STOPPED] Backend PID terminated cleanly.
) else (
    echo [INFO] No .pids\backend.pid file found.
)

if exist ".pids\frontend.pid" (
    set "FPID="
    set /p FPID=<".pids\frontend.pid"
    if not "!FPID!"=="" (
        taskkill /PID !FPID! /T /F >nul 2>&1
    )
    del /Q ".pids\frontend.pid" >nul 2>&1
    echo [STOPPED] Frontend PID terminated cleanly.
) else (
    echo [INFO] No .pids\frontend.pid file found.
)

echo Done.
endlocal
