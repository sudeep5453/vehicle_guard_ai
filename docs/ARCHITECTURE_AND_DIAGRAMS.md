# System Architecture, Data Flow, UML, and Database ER Diagrams

## 1. High-Level System Architecture

```mermaid
flowchart LR
    Inputs["Video Inputs (Webcam / MP4 / AVI / CCTV / RTSP / Demo)"] --> Reader["VideoSource Manager"]
    Reader --> Detector["YOLO11 Detector (yolo11n / yolo11s / best.pt)"]
    Detector --> Tracker["ByteTrack + StrongSORT/OC-SORT Tracker"]
    Tracker --> Parked["Parked Vehicle Classifier"]
    Parked --> Spatial{"Spatial Strategy"}
    Spatial -->|Method A| Fixed["Fixed 2D Euclidean"]
    Spatial -->|Method B| Adaptive["Adaptive Perspective + Homography"]
    Spatial -->|Method C| Depth["Intel DPT-Large + 3D Depth Verification"]
    Fixed --> Activity["Temporal Activity State Machine"]
    Adaptive --> Activity
    Depth --> Activity
    Activity --> Alerts["Alert Manager (Snapshots, Clips, Cooldown, SMTP)"]
    Alerts --> DB[("SQLite via SQLAlchemy")]
    Alerts --> WS["FastAPI WebSockets (/ws/video, /ws/alerts)"]
    DB --> API["FastAPI REST API"]
    WS --> UI["React + Tailwind Dashboard"]
    API --> UI
```

## 2. Data Flow Diagram (Level 1 DFD)

```mermaid
flowchart TD
    User["Security Operator / Researcher"] -->|"Upload Video, Configure Thresholds, Start Feed"| WebUI["React Frontend"]
    WebUI -->|"REST / WebSocket"| FastAPI["FastAPI Backend"]
    FastAPI -->|"Read Frames"| CV["SurveillancePipeline"]
    CV -->|"6-Class Detections"| Track["Multi-Object Tracker"]
    Track -->|"Person & Parked Vehicle Tracks"| SpatialEval["Spatial & Depth Analyzers"]
    SpatialEval -->|"Proximity Pairs"| StateEng["ActivityDetector (Elapsed Timestamps)"]
    StateEng -->|"Trigger Review Event"| AlertMgr["AlertManager"]
    AlertMgr -->|"Save JPEG/MP4"| EvidenceStore["Evidence Folder"]
    AlertMgr -->|"Insert Record"| SQLiteDB[("SQLite DB")]
    CV -->|"Annotated JPEG Frames"| WebUI
    SQLiteDB -->|"Query & CSV Export"| WebUI
```

## 3. Temporal Activity State Machine

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> PROXIMITY : "Proximate >= proximity_warning_sec (3s)"
    PROXIMITY --> LOITERING : "Proximate >= loitering_warning_sec (10s)"
    PROXIMITY --> NORMAL : "Separated >= departure_reset_sec (2s)"
    LOITERING --> INTERACTION_REVIEW : "Proximate >= extended_interaction_sec (20s) or Repeated Approaches"
    LOITERING --> ALERT : "Cooldown Expired"
    INTERACTION_REVIEW --> ALERT : "Cooldown Expired"
    LOITERING --> NORMAL : "Separated >= departure_reset_sec (2s)"
    INTERACTION_REVIEW --> NORMAL : "Separated >= departure_reset_sec (2s)"
    ALERT --> INTERACTION_REVIEW : "Cooldown Active"
    ALERT --> NORMAL : "Separated >= departure_reset_sec (2s)"
```

## 4. UML Use-Case Diagram

```mermaid
flowchart LR
    Operator(["Security Operator"])
    Admin(["ML Engineer / Researcher"])

    UC1(["Monitor Live CCTV / Webcam"])
    UC2(["Upload & Analyze Recorded Video"])
    UC3(["Inspect 3D Depth Heatmaps"])
    UC4(["Review & Dismiss Alerts / Export CSV"])
    UC5(["Download & Curate VIRAT/MEVA Datasets"])
    UC6(["Review & Approve Event Annotations"])
    UC7(["Train Custom YOLO11 Model"])
    UC8(["Run Strategy Evaluation & Benchmarks"])

    Operator --> UC1
    Operator --> UC2
    Operator --> UC3
    Operator --> UC4

    Admin --> UC3
    Admin --> UC5
    Admin --> UC6
    Admin --> UC7
    Admin --> UC8
```

## 5. Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    ALERTS {
        int id PK
        string alert_uid UK
        datetime created_at
        float video_timestamp_sec
        string camera_id
        int person_track_id
        int vehicle_track_id
        string activity_type
        string severity
        string state
        float duration_sec
        int approach_count
        float confidence
        string spatial_method
        string review_status
        string reviewer_notes
        string snapshot_path
        string clip_path
    }
    VIDEO_JOBS {
        int id PK
        string job_uid UK
        string filename
        string source_path
        string processed_path
        string status
        float progress_pct
        string spatial_mode
        int total_frames
        int processed_frames
        float avg_fps
        int alerts_count
    }
    DATASET_ANNOTATIONS {
        int id PK
        string sample_uid UK
        string dataset_source
        string split
        string image_path
        string label_path
        string event_label
        string annotation_origin
        int object_count
        string review_status
    }
    TRAINING_RUNS {
        int id PK
        string run_uid UK
        string base_model
        int epochs
        int imgsz
        int batch_size
        string optimizer
        string status
        int current_epoch
        string checkpoint_path
    }
```
