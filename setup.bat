@echo off
setlocal enabledelayedexpansion
echo ======================================================
echo   VEHICLE GUARD AI - Windows Automatic Setup
echo   VVIT - Dept. of AI & DS (Batch A9)
echo ======================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ not found on PATH.
    exit /b 1
)

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js 18+ not found on PATH.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/6] Creating Python virtual environment...
    python -m venv .venv
)

echo [2/6] Installing Python dependencies...
.\.venv\Scripts\python.exe -m pip install --upgrade pip
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo [GPU] NVIDIA GPU detected. Installing CUDA-enabled PyTorch...
    .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if not exist ".env" (
    echo [3/6] Creating .env from .env.example...
    copy /Y .env.example .env >nul
)

echo [4/6] Downloading pretrained YOLO11 and Intel DPT-Large models...
.\.venv\Scripts\python.exe scripts\download_models.py --all

echo [5/6] Downloading and preparing demonstration dataset subset...
.\.venv\Scripts\python.exe scripts\download_datasets.py --dataset demo --max-videos 4
.\.venv\Scripts\python.exe scripts\generate_demo_data.py
.\.venv\Scripts\python.exe scripts\extract_frames.py
.\.venv\Scripts\python.exe scripts\convert_annotations.py
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --include-synthetic-demo
.\.venv\Scripts\python.exe scripts\validate_dataset.py

echo [6/6] Installing frontend dependencies and initializing SQLite database...
pushd frontend
call npm install
call npm run build
popd
.\.venv\Scripts\python.exe -c "from backend.database import init_db; init_db(); print('[DB] SQLite initialized.')"

echo.
echo [DONE] Setup complete! Run run.bat to start VEHICLE GUARD AI.
endlocal
