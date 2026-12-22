#!/usr/bin/env bash
set -euo pipefail

echo "Stopping VEHICLE GUARD AI project processes..."

for f in .pids/backend.pid .pids/frontend.pid; do
  if [ -f "$f" ]; then
    PID=$(cat "$f")
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
      kill "$PID" 2>/dev/null || true
      echo "[STOPPED] Terminated PID $PID ($f)"
    fi
    rm -f "$f"
  fi
done

echo "Done."
