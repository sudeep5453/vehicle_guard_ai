# VEHICLE GUARD AI — Live Data Integration & Zero-Dummy Guarantee

## 1. End-to-End Real-Time Processing Pipeline

```
Camera / Browser getUserMedia / RTSP / Recorded File
   └──▶ Capture Worker Thread (VideoSource + frame validation + timestamping)
           │  (live: Queue maxsize=2 drop-oldest; recorded: ordered frame buffer)
           ▼
   └──▶ Inference Worker Thread (YOLO11n / YOLO11s / best.pt)
           ├──▶ ByteTrack + StrongSORT/OC-SORT-inspired Tracker (persistent IDs)
           ├──▶ Parked Vehicle Classifier (normalized jitter-tolerant displacement)
           ├──▶ Spatial Proximity Engine (Fixed 2D / Adaptive Perspective / 3D Depth)
           ├──▶ Temporal Activity State Machine (NORMAL → PROXIMITY → LOITERING → INTERACTION_REVIEW → ALERT → RESOLVED)
           ├──▶ AlertManager (snapshots + pre/post-event MP4 clips + cooldowns)
           ├──▶ Batched SQLite WAL Persistence (detection_sessions, vehicle_tracks, person_tracks, detection_events, performance_metrics, alerts)
           └──▶ WebSocketManager Broadcast
                   ├── /ws/video?encoding=binary (4-byte frame_id + JPEG)
                   ├── /ws/detections (detection_update JSON)
                   ├── /ws/stats (1 Hz telemetry + CPU/RAM/GPU usage)
                   └── /ws/alerts (real-time alert trigger push)
```

---

## 2. Explicit Offline vs Empty-Scene Semantics

- **Offline / Stopped / Error State (`is_live_data = false`):**
  - Backend `/api/detection/status`, `/api/dashboard`, and `/api/vehicles/live` explicitly return `vehicle_count: null`, `person_count: null`, `parked_vehicle_count: null`, `moving_vehicle_count: null`, `fps: null`, `inference_ms: null`, and `status: "OFFLINE" | "STOPPED" | "ERROR"`.
  - React Dashboard displays `"Camera Offline"`, `"No Active Stream"`, `"No Live Data"`, and `"Unavailable"` rather than fabricated numbers or simulated timers.
- **Active Stream with Empty Frame (`is_live_data = true`):**
  - When a real frame decodes cleanly and YOLO11 finds zero persons or vehicles, real `0` counts (`vehicle_count: 0`, `person_count: 0`) and real measured `fps` / `inference_ms` are streamed and displayed.
- **Demonstration Mode Isolation:**
  - Demo clips in `datasets/demo/` are never auto-started on boot and never used as fake live telemetry. They must be explicitly launched under **Live Detection -> Demo Mode**.

---

## 3. Synchronization Between Video Frames & Detection Metadata

- Every decoded frame receives a monotonically increasing integer `frame_id` at capture time.
- `/ws/video?encoding=binary` prepends `struct.pack(">I", frame_id)` (4-byte big-endian unsigned integer) ahead of raw JPEG bytes; React decodes it cleanly into a `Blob` URL (revoking previous URLs immediately to prevent memory leaks).
- `/ws/detections` transmits JSON `detection_update` containing matching `frame_id`, `session_id`, `frame_width`, `frame_height`, per-class counts, active track table rows, and active proximity episodes.
- Because bounding box overlays, labels, and HUD bars are rendered directly on the backend frame at inference time, video overlays cannot drift horizontally/vertically on window resize or aspect-ratio letterboxing.
