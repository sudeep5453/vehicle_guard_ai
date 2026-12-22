# Software Requirements Specification (SRS)

## 1. Introduction
### 1.1 Purpose
**VEHICLE GUARD AI** is a real-time computer vision surveillance system developed for final-year B.Tech capstone research at Vasireddy Venkatadri Institute of Technology (VVIT), Department of Artificial Intelligence and Data Science (Batch A9). Its purpose is to detect parked vehicles, monitor nearby pedestrian movements, identify prolonged loitering or review-worthy interactions, and reduce perspective-induced false proximity alarms.

### 1.2 Scope & Ethical Boundaries
- Operates locally using open-weight models without paid cloud APIs.
- Flags behavioral proximity and prolonged loitering for **human review**; red alerts do not assert criminal guilt, vehicle ownership, or identity.
- Never infers authorization or intent from personal appearance.

## 2. Functional Requirements
- **FR-1 Object Detection:** Detect `person`, `car`, `motorcycle`, `truck`, `bus`, and `bicycle` using YOLO11n/YOLO11s and custom fine-tuned weights (`models/best.pt`) with configurable confidence and NMS IoU thresholds.
- **FR-2 Multi-Object Tracking:** Assign persistent person and vehicle IDs using ByteTrack two-stage association augmented with StrongSORT-inspired appearance EMA and OC-SORT-inspired observation-centric occlusion recovery.
- **FR-3 Parked Vehicle Identification:** Classify vehicles as parked when normalized displacement remains below a configurable threshold across an elapsed time window.
- **FR-4 Spatial Analysis Strategies:** Implement Method A (Fixed 2D Euclidean), Method B (Adaptive Perspective + optional homography), Method C (Intel DPT-Large 3D Relative Depth Verification with caching), and a Side-by-Side Comparison mode.
- **FR-5 Temporal Activity State Machine:** Track elapsed real video time across `NORMAL`, `PROXIMITY`, `LOITERING`, `INTERACTION_REVIEW`, and `ALERT` states with repeated-approach detection and duplicate-suppression cooldowns.
- **FR-6 Alerting & Evidence:** Persist alert metadata in SQLite, capture JPEG snapshots and MP4 evidence clips, support CSV export, optional SMTP email notifications via environment variables, and WebSocket push notifications.
- **FR-7 Web Dashboard & Dataset/Training Lifecycle:** Provide a 10-page React dashboard with dataset management, human annotation review, custom YOLO11 training, and independent benchmark evaluation.

## 3. Non-Functional Requirements
- **NFR-1 Hardware Portability:** Auto-detect CUDA GPU availability and seamlessly execute on CPU.
- **NFR-2 Security & Privacy:** Bind backend server to `127.0.0.1` by default, validate upload extensions/sizes, sanitize paths against traversal, and read optional SMTP/RTSP credentials solely from environment variables.
- **NFR-3 Reproducibility:** Scene/camera-grouped dataset splitting (`70/15/15`), deterministic seeds, manifest provenance tracking, and honest separation of measured metrics vs literature reference figures.
