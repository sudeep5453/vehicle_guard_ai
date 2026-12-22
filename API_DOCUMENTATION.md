# VEHICLE GUARD AI — REST & WebSocket API Documentation

**Base URL (Default):** `http://127.0.0.1:8000`  
**WebSocket Base URL:** `ws://127.0.0.1:8000`  
**Interactive Docs:** `http://127.0.0.1:8000/docs`

---

## 1. Root, Health & Analytics

### `GET /`
Returns application name, running status, docs path, health endpoint, and frontend origin.

### `GET /api/health`
Returns server uptime, Python version, PyTorch/CUDA hardware availability, model weights presence (`yolo11n.pt`, `yolo11s.pt`, `best.pt`, `dpt-large`), and connected WebSocket client counts.

### `GET /api/dashboard`
Returns current stream state (`live`), summary KPI counts (`None` when `is_live_data=false`, real integers including `0` when streaming), today's alerts, pending alerts, and recent events.

### `GET /api/analytics?range=15m`
Query parameter `range`: `5m` | `15m` | `1h` | `today` | `7d`.  
Returns SQLite-backed time series (`timeline`), `class_distribution`, `alert_frequency`, and `hourly_activity`.

---

## 2. Camera Discovery & Management

### `GET /api/cameras`
Returns `discovered` (local OpenCV webcams probed via `CAP_DSHOW`/default, browser WebRTC option, demo clips) and `registered` cameras from SQLite (`cameras` table) with RTSP credentials masked (`rtsp://***@host`).

### `POST /api/cameras`
Body:
```json
{
  "camera_id": "cam-01",
  "name": "Main Lot",
  "source_type": "webcam",
  "source_target": "0"
}
```
Registers or updates a camera entry with sanitized `source_target`.

### `GET /api/cameras/{camera_id}/status`
Returns live session status if currently streaming on `{camera_id}`, otherwise the stored SQLite camera record (`OFFLINE` if inactive).

---

## 3. Live Detection & Browser Webcam Ingestion

### `POST /api/detection/start`
Body (`DetectionStartRequest`):
- `source_type`: `"webcam"` | `"browser_webcam"` | `"rtsp"` | `"local"` | `"demo"` | `"uploaded"`
- `source_path`: camera index `"0"`, RTSP URL, or file path
- `camera_id`: string (default `"cam-01"`)
- `spatial_mode`: `"fixed_2d"` | `"adaptive_perspective"` | `"depth_verification"` | `"comparison"`
- `show_depth_overlay`, `show_boxes`, `show_track_ids`, `show_association_lines`, `show_behavior_overlays`, `pose_enabled`, `loop_video`
- `playback_speed` (`0.25`–`4.0`), `performance_profile` (`"low_end"` | `"balanced"` | `"high_accuracy"`), `model_name`, `confidence_threshold`, `iou_threshold`, `imgsz`, `tracking_enabled`

### `POST /api/detection/stop`
Stops capture and inference threads cleanly, flushes pending post-event evidence clips, releases OpenCV camera handles, closes any active recording, and finalizes DB session state (`STOPPED`).

### `POST /api/detection/pause` / `POST /api/detection/resume` / `POST /api/detection/restart`
Pauses inference (without inflating interaction timers), resumes using updated monotonic offset, or cleanly restarts the current source.

### `POST /api/detection/control`
Live runtime adjustment (`action`: `"play"`, `"pause"`, `"resume"`, `"restart"`, `"set_speed"`, `"set_mode"`, `"toggle_depth"`, `"toggle_boxes"`, `"toggle_track_ids"`, `"toggle_association_lines"`, `"toggle_behavior_overlays"`, `"toggle_pose"`, `"update_thresholds"`, `"set_profile"`).

### `POST /api/detection/browser-frame`
Ingests base64 JPEG frames captured via browser `navigator.mediaDevices.getUserMedia` into the bounded latest-frame queue (`{"frame_b64": "...", "camera_id": "...", "session_id": "..."}`).

### `POST /api/detection/snapshot`
Saves the latest processed frame to `evidence/snapshots/manual_*.jpg` and returns `snapshot_url`.

### `POST /api/detection/recording/start` / `POST /api/detection/recording/stop`
Starts or finalizes browser-playable H.264 MP4 recording under `evidence/recordings/`.

### `GET /api/detection/status`
Returns current connection state (`OFFLINE`, `CONNECTING`, `LIVE`, `PAUSED`, `RECONNECTING`, `ERROR`, `STOPPED`, `COMPLETED`), FPS/latency metrics (or `None` offline), active model/device, and session metadata.

### `GET /api/detection/live`
Returns full `status` plus live `detections` and `active_events` arrays.

### `GET /api/detection/history?limit=30&offset=0`
Returns paginated `detection_sessions` and `recent_events` from SQLite.

---

## 4. Vehicle Tracking & Statistics

### `GET /api/vehicles/live`
Returns live tracked vehicles, persons, parked vs moving counts, unique session vehicles, and per-class breakdown (`car`, `motorcycle`, `truck`, `bus`, `bicycle`).

### `GET /api/vehicles/history?session_id=...&vehicle_class=...&limit=100&offset=0`
Returns paginated persisted `vehicle_tracks` summaries.

### `GET /api/vehicles/statistics`
Returns combined live session stats and historical tracked vehicle/person aggregates.

---

## 5. Offline Video Analysis & Depth Frame Inspector

### `POST /api/upload`
Multipart form (`file`, `spatial_mode`, `auto_process`). Validates `.mp4`, `.avi`, `.mov`, `.mkv` extensions and size limit (`500 MB` default), enqueues isolated video job, returns `filename` and `job`.

### `GET /api/videos` / `GET /api/videos/{job_uid}` / `GET /api/video/{job_uid}/progress`
Lists processed upload jobs, available demo clips, or polls progress of a job.

### `POST /api/video/{job_uid}/cancel`
Signals running/queued background video processing worker to abort cleanly and sets status to `CANCELLED`.

### `GET /api/video/{job_uid}/download?format=mp4|csv`
Downloads either the processed annotated H.264 MP4 video (`format=mp4`) or detection timeline CSV (`format=csv`).

### `POST /api/depth/analyze`
Runs one-shot YOLO11 + `Intel/dpt-large` (with automatic fallback explanation if unavailable) + 3-strategy proximity comparison on an uploaded frame/clip or demo video frame.

---

## 6. Alerts, Datasets, Training, Metrics & Settings

### `GET /api/alerts` | `GET /api/alerts/{id}` | `PATCH /api/alerts/{id}` | `GET /api/alerts/{id}/history` | `GET /api/alerts/export`
Supports filtering (`search`, `review_status`, `severity`, `spatial_method`), pagination, CSV export (with `previous_vehicle_id`, `target_vehicle_id`, `risk_score`, `feedback_category`), human review audit trail (`review_history` & `human_reviews`), and categorized false-alarm dismissal (`feedback_category`).

---

## 7. Behavioral Cross-Vehicle & Parking Security Endpoints

### `GET /api/behavior/summary`
Returns live and historical behavioral monitoring aggregates (`total_parked_vehicles`, `visible_persons`, `observed_associations`, `active_cross_vehicle_interactions`, `possible_start_attempts`, `suspicious_interactions`), active `pose_status`, and honest `action_classifier_status`.

### `GET /api/behavior/events?session_id=...&severity=...&limit=50`
Returns live and SQLite-persisted `interaction_events` joined with `behavioral_timelines` steps and `risk_assessments` (`heuristic_risk_score`, `explanation`, `suppression_reasons`).

### `GET /api/behavior/associations?session_id=...&limit=50`
Returns active contextual person-vehicle associations and persisted `person_vehicle_associations` history.

### `GET /api/behavior/timelines/{event_uid}`
Returns ordered chronological behavioral steps for a specific `event_uid`.

### `GET /api/behavior/zones` | `POST /api/behavior/zones`
Reads or updates configurable camera parking-area polygons (`parking_zones`).

---

## 8. Real-Time WebSocket Channels

### `GET /api/datasets` | `POST /api/datasets/download` | `GET /api/datasets/annotations` | `PATCH /api/datasets/annotations/{id}`
Dataset splits, manifest provenance, download control, and manual annotation review workflow.

### `POST /api/training/start` | `GET /api/training/status` | `POST /api/training/select`
YOLO11 custom dataset training execution, progress polling, and checkpoint switching (`yolo11n.pt`, `yolo11s.pt`, `best.pt`).

### `GET /api/metrics` | `POST /api/metrics/evaluate`
Reads `results/metrics.json` and generated PNG charts cleanly, isolating supplied abstract reference benchmarks from independently measured results.

### `GET /api/settings` | `PUT /api/settings` | `POST /api/settings/retention-cleanup`
Updates runtime config (`configs/runtime_settings.json` + SQLite `system_settings`), applies performance profiles (`low_end`, `balanced`, `high_accuracy`), masks RTSP credentials on response, and triggers retention pruning.

---

## 8. Real-Time WebSocket Channels

- `/ws/video?encoding=binary|json`: Streams compressed JPEG video frames (binary protocol: 4-byte big-endian uint32 `frame_id` followed by JPEG bytes) with latest-wins bounded per-client queue and 20s heartbeat.
- `/ws/detections`: Streams JSON `detection_update` payloads (`session_id`, `camera_id`, `frame_id`, `timestamp`, `status`, `fps`, `inference_ms`, `frame_width`, `frame_height`, `vehicle_count`, `person_count`, `parked_vehicle_count`, `moving_vehicle_count`, `unique_vehicle_count`, `class_counts`, `detections`, `active_events`, `new_alerts`).
- `/ws/stats`: Streams periodic (~1 Hz) `stats_update` telemetry and CPU/RAM/GPU metrics (`psutil` / `torch.cuda`).
- `/ws/alerts`: Broadcasts instant `new_alert` JSON notifications on alert generation.
- `/ws/training`: Broadcasts YOLO11 training epoch metrics live.
