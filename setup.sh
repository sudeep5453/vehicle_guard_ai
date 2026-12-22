#!/usr/bin/env bash
set -euo pipefail

echo "======================================================"
echo "  VEHICLE GUARD AI - Linux/macOS Automatic Setup"
echo "  VVIT - Dept. of AI & DS (Batch A9)"
echo "======================================================"

command -v python3 >/dev/null 2>&1 || { echo "[ERROR] python3 is required."; exit 1; }
command -v node >/dev/null 2>&1 || { echo "[ERROR] node is required."; exit 1; }

if [ ! -f ".venv/bin/python" ]; then
  echo "[1/6] Creating Python virtual environment..."
  python3 -m venv .venv
fi

echo "[2/6] Installing Python dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [ ! -f ".env" ]; then
  echo "[3/6] Creating .env from .env.example..."
  cp .env.example .env
fi

echo "[4/6] Downloading pretrained YOLO11 and Intel DPT-Large models..."
.venv/bin/python scripts/download_models.py --all

echo "[5/6] Downloading and preparing demonstration dataset subset..."
.venv/bin/python scripts/download_datasets.py --dataset demo --max-videos 4
.venv/bin/python scripts/generate_demo_data.py
.venv/bin/python scripts/extract_frames.py
.venv/bin/python scripts/convert_annotations.py
.venv/bin/python scripts/prepare_dataset.py --include-synthetic-demo
.venv/bin/python scripts/validate_dataset.py

echo "[6/6] Installing frontend dependencies and initializing SQLite database..."
(cd frontend && npm install && npm run build)
.venv/bin/python -c "from backend.database import init_db; init_db(); print('[DB] SQLite initialized.')"

echo ""
echo "[DONE] Setup complete! Run ./run.sh to start VEHICLE GUARD AI."
