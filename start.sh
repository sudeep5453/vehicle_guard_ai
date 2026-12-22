#!/usr/bin/env bash
set -euo pipefail

echo "======================================================"
echo "  Starting VEHICLE GUARD AI (VVIT Batch A9)"
echo "======================================================"

command -v python3 >/dev/null 2>&1 || { echo "[ERROR] python3 not found."; exit 1; }
command -v node >/dev/null 2>&1 || { echo "[ERROR] node not found."; exit 1; }
[ -f ".venv/bin/python" ] || { echo "[ERROR] Virtual environment missing. Run ./setup.sh first."; exit 1; }
[ -d "frontend/node_modules" ] || { echo "[ERROR] Frontend node_modules missing. Run ./setup.sh."; exit 1; }

mkdir -p .pids logs

echo "[1/5] Checking Python dependencies and SQLite DB..."
.venv/bin/python -c "import fastapi, ultralytics, cv2, torch, psutil; from backend.database import init_db; init_db(); print('[OK] Verified.')"

echo "[2/5] Checking model weights..."
if [ ! -f "models/yolo11n.pt" ]; then
  .venv/bin/python scripts/download_models.py
fi

echo "[3/5] Checking port conflicts (8000 / 5173)..."
if command -v lsof >/dev/null 2>&1; then
  lsof -i:8000 >/dev/null 2>&1 && { echo "[ERROR] Port 8000 already in use."; exit 1; } || true
  lsof -i:5173 >/dev/null 2>&1 && { echo "[ERROR] Port 5173 already in use."; exit 1; } || true
fi

echo "[4/5] Starting FastAPI Backend (http://127.0.0.1:8000)..."
nohup .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 > logs/backend.log 2>&1 &
echo $! > .pids/backend.pid

echo "Waiting for /api/health..."
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "[OK] Backend healthy."
    break
  fi
  sleep 1
done

echo "[5/5] Starting Vite Frontend (http://127.0.0.1:5173)..."
nohup bash -c "cd frontend && npm run dev" > logs/frontend.log 2>&1 &
echo $! > .pids/frontend.pid

sleep 2
echo ""
echo "======================================================"
echo "  VEHICLE GUARD AI is RUNNING"
echo "  Dashboard URL:  http://127.0.0.1:5173"
echo "  Backend Docs:   http://127.0.0.1:8000/docs"
echo "  Stop Command:   ./stop.sh"
echo "======================================================"
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open http://127.0.0.1:5173 >/dev/null 2>&1 || true
fi
