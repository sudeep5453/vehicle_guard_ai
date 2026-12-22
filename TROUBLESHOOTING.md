# VEHICLE GUARD AI — Troubleshooting Guide

## 1. Camera Offline or Cannot Open Webcam (`idx 0`)

- **Symptom:** Starting detection reports `Unable to open webcam source (0)` or shows `Camera Offline`.
- **Checks:**
  1. Close any other app holding the webcam (Teams, Zoom, Windows Camera, another terminal tab).
  2. Click **Refresh** on **Live Detection** to verify discovered camera indices (`GET /api/cameras`).
  3. Switch **Input Source** to **Browser Webcam (getUserMedia)** if the browser owns camera access or the backend runs in an isolated container/sandbox without host DirectShow devices.
  4. Verify Windows Camera Privacy permissions for desktop applications.

## 2. Port Conflict (`8000` or `5173` Already In Use)

- **Symptom:** `start.bat` or `./start.sh` exits reporting port `8000` or `5173` in use.
- **Fix:**
  - Windows: run `stop.bat`. If an older orphaned process holds the port, check `netstat -ano | findstr :8000` and terminate only that PID cleanly.
  - Linux/macOS: run `./stop.sh` or `lsof -i:8000`.

## 3. Slow FPS or High CPU Load on Laptop Without NVIDIA GPU

- **Symptom:** FPS drops below real-time when running on CPU-only laptops (such as `AMD Ryzen 7 7730U` without CUDA).
- **Fixes:**
  1. Open **Settings -> Hardware Performance Profile** and select **Low End (CPU Fast)** (`yolo11n.pt`, `416px`, `adaptive_perspective`, `frame_skip=2`) or **Balanced**.
  2. Keep **3D Depth Verification** and **Depth Overlay** disabled during continuous live streams on CPU-only hardware, because `Intel/dpt-large` monocular depth adds substantial per-inference CPU latency (~4–6s per fresh depth pass). Reserve `Intel/dpt-large` for the **Depth Analysis** inspector or GPU-enabled hosts.

## 4. SQLite Database Locked Error (`database is locked`)

- **Causes & Built-in Safeguard:** Previously concurrent inference + UI writes could contend on SQLite default rollback journal mode.
- **Fix Applied:** WAL mode (`PRAGMA journal_mode=WAL`), `busy_timeout=15000`, batched telemetry flushes (~every 2.5s), and `commit_with_retry()` are enabled in `backend/database.py`. If an old daemon process holds a stale lock, run `stop.bat` / `./stop.sh`, ensure no stale uvicorn process remains, and restart via `start.bat`.

## 5. Browser Video Player Cannot Play Output MP4

- **Fix:** `BrowserCompatibleVideoWriter` uses `imageio-ffmpeg` H.264 (`libx264`, `yuv420p`, `+faststart`) when available. Verify `imageio-ffmpeg` is installed in `.venv` (`python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`).

## 6. WebSocket Shows Disconnected After Backend Restart

- **Behavior:** `useWebSocket.js` reconnects automatically using exponential backoff (`1s` to `8s` cap) with 15s heartbeat pings. Wait a few seconds after backend boot completes (`GET /api/health` = 200 OK).
