# VEHICLE GUARD AI

**Real-Time Vehicle Theft and Vandalism Detection Using Computer Vision**

- **Institution:** Vasireddy Venkatadri Institute of Technology (VVIT)
- **Department:** Department of Artificial Intelligence and Data Science
- **Batch:** A9
- **Project Type:** Final-Year B.Tech Capstone Project

---

## Deployment and database

- Frontend (Vercel): https://vehicleguardai.vercel.app
- Backend (Render): https://vehicle-guard-ai.onrender.com
- Supabase: The project and vehicle_guard schema have been created, but the database connection is not configured. Database persistence and retrieval are not yet operational.
- Evidence snapshots and clips remain local; Supabase file storage is not configured.

## Overview

**VEHICLE GUARD AI** is a local-first computer vision surveillance and analytics application designed to monitor parked vehicles across local webcams, browser-attached cameras (`getUserMedia`), authorized RTSP CCTV feeds, and uploaded surveillance videos. It detects pedestrians and vehicles (`YOLO11`), tracks persistent IDs across occlusions (`ByteTrack` + StrongSORT/OC-SORT-inspired association), identifies stationary parked vehicles, compares three spatial proximity strategies (**Fixed 2D Euclidean**, **Adaptive Perspective**, and **3D Relative Depth Verification** via `Intel/dpt-large`), and emits timestamped behavioral alerts without fabricating telemetry or inferring criminal intent.

---

## Key Implemented Features

1. **YOLO11 Object Detection (`computer_vision/detector.py`)**:
   - Priority support for `models/best.pt`, `models/yolo11s.pt`, and `models/yolo11n.pt` (lightweight default).
   - Unified 6-class schema (`0: person`, `1: car`, `2: motorcycle`, `3: truck`, `4: bus`, `5: bicycle`) with dynamic metadata class-remapping.
   - Automatic CUDA GPU detection and CPU fallback, live configurable confidence (`0.40`), NMS IoU (`0.50`), `imgsz` (`416`/`640`/`800`), and per-class vehicle counts.
2. **Multi-Object Tracking & Parked Vehicle Classifier (`computer_vision/tracker.py`, `computer_vision/parked_vehicle.py`)**:
   - **ByteTrack** two-stage association with an 8-state Kalman filter (`dt`), **StrongSORT-inspired** HSV appearance gallery EMA, and **OC-SORT-inspired** observation recovery.
   - Tracks `first_seen_ts`, `last_seen_ts`, `visible_duration_sec`, jitter-filtered `stationary`/`moving` status, currently visible vs session-unique vehicle counts, and source-switch state isolation.
3. **Decoupled Real-Time Capture & Inference Workers (`backend/services/detection_service.py`, `computer_vision/video_processor.py`)**:
   - Separate capture thread + latest-frame-wins bounded queue (`maxsize=2`) + dedicated inference thread.
   - Supports Windows DirectShow (`CAP_DSHOW`) webcams, browser `getUserMedia` camera uploads, RTSP streams (credential-masked `rtsp://***@host`), and finite/loopable recorded footage.
   - Exponential backoff reconnection and explicit states (`CONNECTING`, `LIVE`, `PAUSED`, `RECONNECTING`, `OFFLINE`, `ERROR`, `STOPPED`, `COMPLETED`).
4. **Three Spatial Strategies + Temporal Activity Engine (`computer_vision/activity_detector.py`, `alert_manager.py`)**:
   - Side-by-side selectable strategies (`fixed_2d`, `adaptive_perspective`, `depth_verification`, `comparison`) with lazy `Intel/dpt-large` loading and automatic Adaptive Perspective fallback notice.
   - Temporal state machine (`NORMAL` -> `PROXIMITY` -> `LOITERING` -> `INTERACTION_REVIEW` -> `ALERT` -> `RESOLVED`) with pre/post-event evidence MP4 clip buffering, snapshots, cooldowns, human review audit trail, and optional SMTP email alerts.
5. **Cross-Vehicle Behavioral, Pose & Risk Engine (`computer_vision/parking_event_detector.py`, `person_vehicle_association.py`, `cross_vehicle_interaction.py`, `pose_analyzer.py`, `start_attempt_detector.py`, `risk_assessment.py`, `action_recognition.py`)**:
   - Tracks 8-state vehicle parking lifecycles (`ENTERING` -> `MOVING` -> `STOPPING` -> `PARKED` -> `OCCUPIED` -> `INTERACTION` -> `DEPARTING` -> `LOST`), contextual person-vehicle associations (`OBSERVED_ARRIVAL`, `PASSENGER_OR_SHARED`, `UNCERTAIN`, `PEDESTRIAN_NO_VEHICLE`), and 10-state cross-vehicle behavioral timelines.
   - Runs selective `models/yolo11n-pose.pt` keypoint analysis near parked vehicles, maps approximate vehicle interaction regions (`is_approximate=True`) or calibrated overrides, and computes explainable heuristic risk scores (`GREEN`/`YELLOW`/`ORANGE`/`RED`) with false-alarm suppression.
   - Implements a `PoseSequenceGRUClassifier` training/inference scaffold (`training/train_action_classifier.py`) that honestly reports `UNAVAILABLE` unless trained on validated temporal action data.
6. **SQLite WAL Persistence & Full-Stack WebSocket Dashboard (`backend/`, `frontend/`)**:
   - 19 SQLite tables (`alerts`, `video_jobs`, `dataset_annotations`, `training_runs`, `cameras`, `detection_sessions`, `vehicle_tracks`, `person_tracks`, `detection_events`, `performance_metrics`, `system_settings`, `review_history`, `parking_sessions`, `person_vehicle_associations`, `interaction_events`, `behavioral_timelines`, `risk_assessments`, `alert_evidence`, `human_reviews`) under WAL mode.
   - Binary/JSON WebSocket streaming (`/ws/video`, `/ws/detections`, `/ws/stats`, `/ws/alerts`, `/ws/training`) powering live KPIs, Intelligent Vehicle Security Monitoring cards & dynamic behavioral timelines, 8 Recharts telemetry charts (`5m`/`15m`/`1h`/`Today`/`7d`), live association/behavior/pose toggles, upload progress + cancel + CSV download, and categorized human review feedback.

---

## Quick Launch Commands

### 1. First-Time Setup
- **Windows:** `setup.bat`
- **Linux / macOS:** `chmod +x setup.sh start.sh stop.sh run.sh && ./setup.sh`

### 2. Start & Stop Application (One-Click Scripts with Port Checks & Health Wait)
- **Windows:**
  ```bat
  start.bat
  ```
  Stop all project processes cleanly:
  ```bat
  stop.bat
  ```
- **Linux / macOS:**
  ```bash
  ./start.sh
  ./stop.sh
  ```
- Legacy aliases `run.bat` and `run.sh` delegate directly to `start.bat` / `start.sh`.

### 3. Application URLs
- **Web Dashboard:** `http://127.0.0.1:5173`
- **Backend REST API & Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Backend Health Endpoint:** `http://127.0.0.1:8000/api/health`

### 4. Run Automated Verification & Frontend Production Build
```bash
.venv/Scripts/python.exe -m pytest tests/ -v
cd frontend && npm run build
```

---

## Engineering Audit, Test & Operations Reports

- [Project Audit](PROJECT_AUDIT.md)
- [Bug Fix Report](BUG_FIX_REPORT.md)
- [Live Data Integration](LIVE_DATA_INTEGRATION.md)
- [Behavioral Analysis & Cross-Vehicle Report](BEHAVIORAL_ANALYSIS_REPORT.md)
- [API & WebSocket Documentation](API_DOCUMENTATION.md)
- [Test Verification Report](TEST_REPORT.md)
- [Measured Performance Report](PERFORMANCE_REPORT.md)
- [Camera Setup Guide](CAMERA_SETUP_GUIDE.md)
- [Troubleshooting Guide](TROUBLESHOOTING.md)

## Academic Project Documentation (`docs/`)

- [Installation Guide](docs/INSTALLATION_GUIDE.md)
- [User Manual](docs/USER_MANUAL.md)
- [Dataset Description](docs/DATASET_DESCRIPTION.md)
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [System Architecture, DFD, UML & ER Diagrams](docs/ARCHITECTURE_AND_DIAGRAMS.md)
- [Module Descriptions & Algorithms](docs/MODULES_AND_ALGORITHMS.md)
- [Training Methodology](docs/TRAINING_METHODOLOGY.md)
- [Limitations & Future Scope](docs/LIMITATIONS_AND_FUTURE_SCOPE.md)
- [Viva Questions & Answers](docs/VIVA_QUESTIONS.md)
- [Presentation Outline](docs/PRESENTATION_OUTLINE.md)

---

## Research & Open-Source References

1. **VIRAT Video Dataset Release 2.0:** Oh et al., *A Large-scale Benchmark Dataset for Event Recognition in Surveillance Video*, CVPR 2011. https://viratdata.org/
2. **MEVA Dataset:** Corona et al., *MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection*, WACV 2021. https://mevadata.org/ | https://registry.opendata.aws/mevadata/
3. **YOLO11:** Ultralytics YOLO11 (`yolo11n.pt`, `yolo11s.pt`). https://docs.ultralytics.com/models/yolo11/
4. **ByteTrack:** Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
5. **StrongSORT:** Du et al., *StrongSORT: Make DeepSORT Great Again*, IEEE TMM 2023.
6. **OC-SORT:** Cao et al., *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking*, CVPR 2023.
7. **Intel DPT-Large:** Ranftl, Bochkovskiy, and Koltun, *Vision Transformers for Dense Prediction*, ICCV 2021. https://huggingface.co/Intel/dpt-large
