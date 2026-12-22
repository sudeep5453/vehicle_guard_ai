# VEHICLE GUARD AI — Cross-Vehicle Theft & Vandalism Behavioral Analysis Report

**Module Suite:** `computer_vision/` Behavioral Security Architecture (`YOLO11` + `ByteTrack` + `YOLO11n-Pose`)  
**Institution:** Vasireddy Venkatadri Institute of Technology (VVIT), Dept. of AI & Data Science (Batch A9)

---

## 1. Architecture & Algorithm Overview

To monitor cross-vehicle interactions (e.g., a person arriving on Motorcycle V001, parking it, and then interacting with or moving another parked Motorcycle V002) as well as suspicious behavior by walk-in pedestrians without prior vehicle links, `SurveillancePipeline` coordinates seven specialized modules:

```mermaid
flowchart TD
    Frame["Live Frame / Video"] --> Det["YOLO11 Detector (6 classes)"]
    Det --> Trk["ByteTrack + OC-SORT/StrongSORT Recovery"]
    Trk --> Park["ParkingEventDetector (ENTERING -> MOVING -> STOPPING -> PARKED -> OCCUPIED -> INTERACTION -> DEPARTING -> LOST)"]
    Trk --> Assoc["PersonVehicleAssociationEngine (Co-arrival velocity sync, dismount/exit, depth consistency)"]
    Trk --> Spatial["Adaptive Perspective / Fixed 2D / 3D Relative Depth"]
    Trk --> Pose["Selective YOLO11n-Pose (models/yolo11n-pose.pt on near-vehicle person crops)"]
    Park --> CVI["CrossVehicleInteractionEngine (10-state behavioral machine)"]
    Assoc --> CVI
    Spatial --> CVI
    Pose --> Reg["VehicleInteractionRegionMapper (BBox zones is_approximate=True / Calibrated zones)"]
    Reg --> Start["StartAttemptDetector (Mounting, handlebar/ignition agitation, vehicle movement)"]
    Pose --> Start
    Start --> Risk["RiskAssessmentEngine (Heuristic Score 0-100, GREEN/YELLOW/ORANGE/RED, Suppression)"]
    CVI --> Alerts["AlertManager (Instant Red Review Alert + Async 10s Pre / 10s Post MP4 Ring Buffer)"]
```

---

## 2. Implemented Core Behavioral Modules

1. **`computer_vision/parking_event_detector.py` (`ParkingEventDetector`)**
   - Tracks full 8-state vehicle lifecycle: `ENTERING`, `MOVING`, `STOPPING`, `PARKED`, `OCCUPIED`, `INTERACTION`, `DEPARTING`, `LOST`.
   - Enforces configurable `parking_confirmation_sec` (default `5.0s`) over perspective-normalized bounding-box displacement so brief traffic stops are never marked parked.
   - Detects rider/occupant overlap and emits `DISMOUNT_OR_EXIT` transitions cleanly. Supports configurable parking polygon zones (`parking_zones`).

2. **`computer_vision/person_vehicle_association.py` (`PersonVehicleAssociationEngine`)**
   - Establishes contextual links (`OBSERVED_ARRIVAL`, `PASSENGER_OR_SHARED`, `UNCERTAIN`, `PEDESTRIAN_NO_VEHICLE`) using synchronized arrival velocities, riding/occupant overlap, dismount events, and optional DPT depth alignment.
   - Prevents walk-in pedestrians interacting with an **already-parked** vehicle from being falsely tagged as its original rider.
   - Never infers legal ownership or uses biometric/facial recognition.

3. **`computer_vision/pose_analyzer.py` (`YOLO11PoseAnalyzer`) & `computer_vision/interaction_regions.py`**
   - Runs `models/yolo11n-pose.pt` selectively only on cropped padded regions (`imgsz=256`) of persons near monitored vehicles to keep CPU overhead low (`23.25 ms` measured on CPU host).
   - Evaluates multi-frame temporal pose cues (`>= 3` frames): wrist oscillation energy near vehicle, reaching toward vehicle, torso bending, and motorcycle mounting/seated posture. Low-confidence or occluded keypoints are explicitly flagged `uncertain_low_pose_confidence`.
   - Subdivides motorcycles (`handlebar`, `ignition`, `seat`, `rear_storage`, `wheel`) and cars (`driver_door`, `passenger_door`, `window`, `bonnet`, `boot`) with explicit `is_approximate=True` unless overridden by calibrated camera coordinates (`is_approximate=False`). Bounding-box-only fallback probes require falling directly inside a region box so passive bystanders standing outside are not escalated as physical contact.

4. **`computer_vision/start_attempt_detector.py` & `computer_vision/risk_assessment.py`**
   - Computes observable interaction labels (`Vehicle interaction observed`, `Possible ignition-area interaction`, `Possible start attempt`, `Vehicle movement after interaction`, `Suspicious cross-vehicle activity`).
   - Strictly forbids claiming `"Engine Started"` without authorized vehicle sensor telemetry and never labels visual detections as `"Confirmed Theft"`.
   - Evaluates a transparent `heuristic_risk_score` (`0–100`, explicitly labeled heuristic, not a theft probability) mapped to `GREEN`, `YELLOW`, `ORANGE`, and `RED` (high-priority human review), with immediate escalation when strong mounting/interaction precedes vehicle movement.
   - Applies false-alarm suppressors for brisk walking-past trajectories (`speed`, `straightness`), returning to previously associated own vehicles (`-22`), brief incidental proximity (`< 1.5s`), occlusion recovery uncertainty (`recovered_from_occlusion=True`), and Adaptive Perspective / Depth filtering.

5. **`computer_vision/action_recognition.py` & `training/train_action_classifier.py`**
   - Implements a PyTorch `PoseSequenceGRUClassifier` covering 11 temporal classes (`Normal parking`, `Walking past`, `Vehicle approach`, `Motorcycle mounting`, `Motorcycle dismounting`, `Vehicle interaction`, `Repeated interaction`, `Possible start attempt`, `Vehicle pushing`, `Suspected tampering`, `Suspected vandalism`).
   - **Honest Status Gating (`UNAVAILABLE`):** Local `datasets/manifests/dataset_manifest.json` (`27,000` annotated VIRAT/MEVA frames) contains `26,224` `Normal activity` and `776` `Vehicle interaction` labels — zero annotated theft/vandalism pose-sequence clips. Consequently, `TemporalActionClassifier` explicitly reports `status="UNAVAILABLE"` and does not fabricate action predictions; runtime relies on observable multi-signal behavioral rules and multi-frame YOLO11-Pose cues.

6. **Database, Real-Time Alerts & Dashboard Integration**
   - Added 7 SQLite tables (`parking_sessions`, `person_vehicle_associations`, `interaction_events`, `behavioral_timelines`, `risk_assessments`, `alert_evidence`, `human_reviews`) plus 9 additive columns on `alerts` (with safe backup created at `vehicle_guard.db.bak_behavioral_20261216`).
   - Upgraded `AlertManager` with a compressed JPEG ring buffer supporting `10s pre + 10s post` evidence clip writing via non-blocking background threads without delaying instant dashboard popups or REST alerts.
   - Added the **`Intelligent Vehicle Security Monitoring`** section in `DashboardPage.jsx`, live association/behavior/pose toggles in `LiveDetectionPage.jsx`, false-alarm review category feedback (`FRIENDS_EXCHANGING`, `SHARED_FAMILY_VEHICLE`, `MECHANIC_OR_ATTENDANT`, `WALKING_PAST`, `OCCLUSION_ID_SWAP`, `COLLECTING_BELONGINGS`) in `AlertHistoryPage.jsx`, and behavioral timing configuration in `SettingsPage.jsx`.

---

## 3. Scenario Verification Breakdown (Simulated Tracking vs Real Footage)

### A. Controlled / Simulated Tracking Scenarios (`tests/test_behavioral_analysis.py`)
All 11 required scenarios were executed via `pytest` against the actual CV engines (`ParkingEventDetector`, `PersonVehicleAssociationEngine`, `AdaptivePerspectiveAnalyzer`, `VehicleInteractionRegionMapper`, `YOLO11PoseAnalyzer`, `StartAttemptDetector`, `RiskAssessmentEngine`, and `CrossVehicleInteractionEngine`) using controlled object track trajectories and keypoint sequences:

| Scenario | Test Case | Verification Mode | Outcome |
|---|---|---|---|
| **TEST 1** | Park Bike A & walk away | Controlled/Simulated Tracking | **PASSED** (`PARKED`, `is_separated=True`, `GREEN`, 0 alerts) |
| **TEST 2** | Park Bike A & walk briskly past Bike B | Controlled/Simulated Tracking | **PASSED** (`walking_past_trajectory_suppressed`, no `RED`/alert) |
| **TEST 3** | Park Bike A & stand near Bike B (~3.6s) | Controlled/Simulated Tracking | **PASSED** (`OTHER_VEHICLE_PROXIMITY`, `YELLOW` Monitoring) |
| **TEST 4** | Park Bike A & repeated handlebar interaction on Bike B | Controlled/Simulated Tracking | **PASSED** (`ORANGE`/`RED`, handlebar/ignition contact, timeline >= 3 steps) |
| **TEST 5** | Park Bike A, mount Bike B & start-area manipulation | Controlled/Simulated Tracking | **PASSED** (`RED` `HIGH_PRIORITY_REVIEW` < 8s; no "Engine Started" / "Confirmed Theft") |
| **TEST 6** | Park Bike A & move Bike B after interaction | Controlled/Simulated Tracking | **PASSED** (`RED` `HIGH_PRIORITY_REVIEW`, post-interaction vehicle movement detected) |
| **TEST 7** | Walk-in pedestrian (no prior vehicle) repeatedly interacts with parked Bike B | Controlled/Simulated Tracking | **PASSED** (`PEDESTRIAN_NO_VEHICLE`, alert raised without prior vehicle association) |
| **TEST 8** | Person returns to own previously associated Bike A | Controlled/Simulated Tracking | **PASSED** (`is_cross_vehicle=False`, `returning_to_previously_associated_vehicle` suppression, no `RED` alert) |
| **TEST 9** | Two people cross paths behind foreground parked cars | Controlled/Simulated Tracking | **PASSED** (`rejected_by_perspective`, 0 false alerts) |
| **TEST 10** | Person temporarily occluded behind vehicle (`recovered_from_occlusion=True`) | Controlled/Simulated Tracking | **PASSED** (`uncertain_tracking=True`, blocked from `RED` alert) |
| **TEST 11** | Multiple motorcycles (`V101`, `V102`, `V103`) & persons (`P1`, `P2`) concurrently | Controlled/Simulated Tracking | **PASSED** (Independent pair states: `P1->V102` escalated while `P2->V103` stayed `GREEN`) |

### B. Actual Real Surveillance Video Verification
1. **`tests/test_behavioral_analysis.py::test_real_video_footage_behavioral_pipeline_verification`:**
   - **Source Footage:** Real MEVA surveillance clip `datasets/demo/ex013-enter-vehicle.mp4` (`yolo11n.pt` + `yolo11n-pose.pt` + `ByteTrack`).
   - **Outcome:** **PASSED** — verified live multi-object vehicle/person detections, selective `YOLO11n-Pose` readiness, parking state tracking, and `action_classifier_status == UNAVAILABLE`.
2. **Live Full-Clip Host Server + WebSocket Execution (`datasets/demo/ex013-enter-vehicle.mp4` via `http://127.0.0.1:5173`):**
   - Streamed `195` synchronized `detection_update` JSON frames (`/ws/detections`) and `195` binary video frames (`/ws/video?encoding=binary`).
   - Measured CPU performance: **`16.04 FPS`** average processing speed, **`49.18 ms`** YOLO11n inference, and **`23.25 ms`** selective `YOLO11n-Pose` crop inference, persisting `parking_sessions` cleanly in `vehicle_guard.db`.

---

## 4. Known Limitations & Ethical Safeguards
- **Short Public Demo Clip Duration:** Available downloaded demo clips (`ex013-enter-vehicle.mp4` ~6.5s) are shorter than the default 10s loitering window, and no real multi-vehicle bike-switching theft recordings exist locally in public VIRAT/MEVA archives; thus cross-vehicle theft-like scenarios (`TEST 1`–`TEST 11`) are verified via controlled/simulated tracks while detection, tracking, pose extraction, parking confirmation, and streaming are verified on real MEVA video.
- **No Learned Action Classifier:** Without consent-based or human-reviewed temporal pose sequences for vandalism/tampering (`training/train_action_classifier.py`), `TemporalActionClassifier` remains `UNAVAILABLE`.
- **Bounding-Box Region Approximation:** Without camera-specific zone calibration, handlebar/ignition/door boxes are strictly approximate bbox subdivisions (`is_approximate=True`).
- **No Criminal/Ownership Claims:** High-priority (`RED`) alerts always indicate behavioral anomalies for human review — never confirmed theft or legal ownership conclusions.
