# VEHICLE GUARD AI — Camera & Video Source Setup Guide

## 1. Supported Video Input Sources

VEHICLE GUARD AI supports five input configurations without requiring paid APIs:

1. **Server Local Webcam (OpenCV)** — Laptop integrated webcam or USB UVC camera connected directly to the machine running FastAPI.
2. **Browser Webcam (`getUserMedia`)** — Camera attached to the client browser device; transmits compressed JPEG frames via `POST /api/detection/browser-frame` with single-in-flight backpressure.
3. **Authorized RTSP / IP CCTV Stream** — IP camera network feed (`rtsp://...` or `http://...`).
4. **Local CCTV Video Files** — Recorded `.mp4`, `.avi`, `.mov`, or `.mkv` clips processed sequentially with frame-accurate timestamps.
5. **Demonstration Mode (Disabled by Default)** — Explicit operator selection under Live Detection for repeatable academic demonstrations (`datasets/demo/`).

---

## 2. Windows Local Webcam Configuration

- OpenCV on Windows uses **DirectShow (`cv2.CAP_DSHOW`)** automatically for numeric camera indices (`0`, `1`, ...), falling back to the default backend if unavailable.
- Check detected cameras anytime via **Live Detection -> Refresh** (calls `GET /api/cameras`).
- Ensure Windows **Settings -> Privacy & Security -> Camera** allows desktop apps and browsers to access the webcam.
- Do not open the same camera index simultaneously in Zoom, OBS, or Camera app while running server OpenCV capture.
- When `Stop Detection` is clicked or the backend exits, VEHICLE GUARD AI calls `VideoCapture.release()` and joins the capture thread before returning so the hardware LED turns off immediately.

---

## 3. Browser Webcam (`getUserMedia`) Setup

- Access the frontend via `http://127.0.0.1:5173` or `http://localhost:5173` (secure/localhost context required by browsers for `navigator.mediaDevices.getUserMedia`).
- Select **Browser Webcam (getUserMedia)** in the **Live Detection** page and click **Start Detection**.
- Approve the browser's camera permission dialog.
- When paused or stopped, all browser `MediaStreamTrack` objects are explicitly stopped cleanly (`track.stop()`).

---

## 4. Authorized RTSP CCTV Setup & Credential Safety

1. Ensure the IP camera is reachable on the same LAN and authorization is verified for your surveillance setup.
2. Format RTSP URL safely, e.g. `rtsp://username:password@192.168.1.50:554/Streaming/Channels/101`.
3. Optionally store `DEFAULT_RTSP_URL` in `.env` (never commit `.env`).
4. All REST API responses, WebSocket messages, UI fields, and logs redact credentials automatically (`rtsp://***@192.168.1.50:554/...`).

---

## 5. Reconnection & Latency Behavior

- Live streams use a dedicated capture thread and bounded 2-frame queue (`latest-frame wins`) so slow CPU inference increases `dropped_frames` cleanly instead of queuing unbounded multi-second delay.
- If a live webcam or RTSP feed drops momentarily, the state transitions from `LIVE` to `RECONNECTING` with exponential backoff (`reconnect_backoff_sec * 2^(attempt-1)`, capped at `30s`, up to `reconnect_max_attempts`), transitioning cleanly to `ERROR` if exhausted.
