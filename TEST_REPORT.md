# VEHICLE GUARD AI — Automated & Live Verification Test Report

**Test Environment:** Windows 10/11, Python 3.11.9 (`.venv`), Node/Vite 7.3.8, CPU-only host (`AMD Ryzen 7 7730U`, 15.28 GB RAM).

---

## 1. Automated `pytest` Suite Results (Post-Final-Edit Run)

Executed command:
```bat
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
- **Outcome:** **`37 passed` / `0 failed` / `0 skipped`** (post-final-edit run, duration `79.34s`, exit code `0`).

| Test Module | Test Case | Result | Scope Verified |
|---|---|---|---|
| `tests/test_backend_api.py` | `test_health_and_dashboard_endpoints` | PASSED | `/api/health`, `/api/dashboard` structure & hardware report |
| `tests/test_backend_api.py` | `test_settings_get_and_update` | PASSED | Settings persistence and restore |
| `tests/test_backend_api.py` | `test_alerts_crud_review_and_csv_export` | PASSED | Alert listing, detail lookup, review update + review history, CSV export |
| `tests/test_backend_api.py` | `test_upload_validation_and_datasets_metrics_endpoints` | PASSED | Extension rejection (400), valid MP4 upload, datasets/training/metrics/status routes |
| `tests/test_backend_api.py` | `test_websocket_channels_connect` | PASSED | `/ws/video`, `/ws/alerts`, `/ws/training` WebSocket connectivity |
| `tests/test_behavioral_analysis.py` | `test_scenario_01_park_and_walk_away_normal` .. `test_scenario_11_multi_motorcycle_multi_person_independence` | PASSED (11/11) | Controlled/simulated tracking verification for scenarios TEST 1–TEST 11 (normal parking, walking past, standing proximity, handlebar manipulation, mount/start attempt, vehicle movement, walk-in pedestrian, return to own vehicle, crossing paths behind vehicles, occlusion recovery uncertainty, multi-vehicle independence) |
| `tests/test_behavioral_analysis.py` | `test_interaction_regions_marked_approximate_and_calibrated_override` | PASSED | BBox subdivision `is_approximate=True` vs calibrated region override |
| `tests/test_behavioral_analysis.py` | `test_temporal_action_classifier_reports_unavailable_without_validated_model` | PASSED | Honest `UNAVAILABLE` gating when validated temporal action model is absent |
| `tests/test_behavioral_analysis.py` | `test_alert_manager_behavioral_10s_buffer_non_blocking` | PASSED | Compressed JPEG 10s ring buffer + non-blocking alert emission + post-event clip finalize |
| `tests/test_behavioral_analysis.py` | `test_behavior_api_and_human_review_persistence` | PASSED | `/api/behavior/summary`, `/api/behavior/events`, `/api/behavior/associations`, `/api/behavior/zones` & `HumanReviewRecord` `feedback_category` persistence |
| `tests/test_behavioral_analysis.py` | `test_real_video_footage_behavioral_pipeline_verification` | PASSED | **Real footage verification** on MEVA clip `datasets/demo/ex013-enter-vehicle.mp4` (`yolo11n.pt` + `yolo11n-pose.pt` + behavioral summary) |
| `tests/test_cv_pipeline.py` | `test_yolo11_model_loading_and_coco_remapping` | PASSED | `yolo11n.pt` load, COCO class remapping, blank image inference |
| `tests/test_cv_pipeline.py` | `test_yolo11_detects_real_objects_if_demo_exists` | PASSED | Real vehicle/person detection on `datasets/demo/` video frame |
| `tests/test_cv_pipeline.py` | `test_tracker_bytetrack_two_stage_and_ocsort_recovery` | PASSED | ByteTrack low-conf recovery & OC-SORT re-identification across occlusion |
| `tests/test_cv_pipeline.py` | `test_parked_vehicle_detection_over_time_window` | PASSED | Stationary `[PARKED]` vs moving classification over elapsed time |
| `tests/test_cv_pipeline.py` | `test_fixed_2d_vs_adaptive_perspective_false_alarm_rejection` | PASSED | Distant pedestrian false alarm rejection via Adaptive Perspective |
| `tests/test_cv_pipeline.py` | `test_depth_estimation_and_depth_verification` | PASSED | `Intel/dpt-large` local inference, frame-interval caching, depth-plane filtering |
| `tests/test_cv_pipeline.py` | `test_activity_detector_real_time_state_machine_and_alerts` | PASSED | `NORMAL -> PROXIMITY -> LOITERING/ALERT` timers, cooldown, snapshot & MP4 clip save |
| `tests/test_dataset_pipeline.py` | `test_extract_frames_deduplicates_identical_frames` | PASSED | Duplicate frame hashing & filtering |
| `tests/test_dataset_pipeline.py` | `test_virat_and_meva_annotation_conversion` | PASSED | Event & bounding-box conversion into unified 6-class YOLO labels |
| `tests/test_dataset_pipeline.py` | `test_dataset_validation_if_prepared` | PASSED | Validation of prepared 27,000-frame split, hashes, and `dataset.yaml` |
| `tests/test_e2e_realtime.py` | `test_offline_state_has_no_fabricated_live_data` | PASSED | Explicit `OFFLINE`/`is_live_data=False`/`null` counts when disconnected (TEST 1) |
| `tests/test_e2e_realtime.py` | `test_rtsp_credential_redaction_and_camera_endpoints` | PASSED | RTSP credential redaction (`rtsp://***@host`) & camera CRUD (TEST 6/Security) |
| `tests/test_e2e_realtime.py` | `test_browser_webcam_empty_scene_returns_real_zero_and_lifecycle` | PASSED | `browser_webcam` empty frame = real `0` counts, snapshot, pause/resume/stop cleanup (TEST 5 & 7) |
| `tests/test_e2e_realtime.py` | `test_real_video_inference_tracking_and_binary_websocket` | PASSED | Live video inference + `/ws/video?encoding=binary` 4B `frame_id` JPEG + `/ws/detections` + `/ws/stats` + repeat start/stop thread safety (TEST 3, 4, 7, 8) |
| `tests/test_e2e_realtime.py` | `test_tracker_unique_count_and_activity_resolved_state` | PASSED | Unique session vehicle tracking, `RESOLVED` state transition, pre+post-event clip flush (TEST 4 & 9) |
| `tests/test_e2e_realtime.py` | `test_video_job_progress_cancel_and_csv_download` | PASSED | Uploaded MP4 processing, progress polling, CSV result download, cancel endpoint |

---

## 2. Frontend Production Build Check

Executed command:
```bat
cd frontend; npm run build
```
- **Outcome:** **`PASSED`** (Exit code `0`, `✓ 2009 modules transformed`, `✓ built in 9.50s`).

### Live Real-Video Host WebSocket + Behavioral Verification (`datasets/demo/ex013-enter-vehicle.mp4`)
- Verified via live Vite proxy (`http://127.0.0.1:5173` -> FastAPI `http://127.0.0.1:8000`) with `yolo11n.pt`, selective `yolo11n-pose.pt`, and behavioral analysis active:
  - Streamed **`195`** synchronized `/ws/detections` updates and **`195`** binary `/ws/video` JPEG frames (`16.04 FPS` average, **`49.18 ms`** YOLO11n inference, **`23.25 ms`** selective `YOLO11n-Pose` inference).
  - Verified `/api/behavior/summary`, `/api/behavior/events`, `parking_sessions` SQLite persistence, and `action_classifier_status == "UNAVAILABLE"`.

---

## 3. Live Host Server, Webcam & Multi-Profile Soak Verification

Executed against live FastAPI (`http://127.0.0.1:8000`) and Vite React Dev Server (`http://127.0.0.1:5173`):

- **Vite Proxy & Live Health (`TEST 1 / HTTP / WS`):** `GET http://127.0.0.1:5173/` -> `200 OK`; `GET http://127.0.0.1:5173/api/health` -> `200 OK`; initial `/api/dashboard` reported `is_live_data: false`, `status: "OFFLINE"`, `total_vehicles: null`, `total_pedestrians: null`, `current_fps: null`.
- **Live Physical Webcam (`TEST 2`):** Discovered host camera `webcam-0` (`Local Webcam #0`, `CAP_DSHOW`, `640x480`). Streamed live webcam inference via WebSockets (`8` frames observed, avg **`8.20 FPS`**, avg YOLO inference **`94.68 ms`**), stopped cleanly (`status: "STOPPED"`, camera released).
- **Continuous Parking Video Runs & Profile Comparison (`TEST 3, 4, 8, 10, 12`):**
  - **Low End (`22.2s`):** `avg_processing_fps = 25.27`, `avg_inference_ms = 34.43 ms`, `dropped_frames = 0`, `unique_vehicles_max = 9`.
  - **Balanced (`40.6s`):** `avg_processing_fps = 19.89`, `avg_inference_ms = 46.01 ms`, `dropped_frames = 0`, `unique_vehicles_max = 13`.
  - Verified SQLite WAL persistence after runs (`1` alert, `1` video_job, `498` dataset_annotations preserved; `3` cameras, `3` detection_sessions, `36` tracked vehicles, `24` performance_metrics rows persisted) and live `/api/vehicles/live` offline state reset (`class_counts` all `0`, counts `null`, `status: "OFFLINE"`).

---

## 4. Tests Blocked / Partially Scoped

- **Chrome DevTools Automated Browser Inspection (`BLOCKED`):** Attempting to connect Chrome DevTools MCP (`list_pages`) failed because host Chrome remote debugging is not active (`DevToolsActivePort` missing at `C:\Users\Dell\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`). Interactive DOM/console/network inspection in the live Chrome UI remains pending user browser debugging activation, while Vite production compilation (`npm run build`), Vite API proxy (`200 OK`), and WebSocket wire protocols were directly verified programmatically.
- **Extended 10-Minute Soak (`TEST 11`, Partial Scope):** Verified continuous stability for `40.6s` (`Balanced`) and `22.2s` (`Low End`) with `0` dropped frames and `0` worker errors; a full continuous 600-second run was not held open in automated execution due to time bounds, and noted as partial scope.
- **NVIDIA CUDA GPU Execution (`Not Applicable on Host`):** Host machine lacks an NVIDIA GPU (`cuda_available: false`); CPU path ran all tests cleanly while CUDA code paths could not be physically executed on this hardware.
