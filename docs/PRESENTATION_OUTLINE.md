# Project Presentation Outline (12-Slide Structure)

1. **Title Slide:** VEHICLE GUARD AI — Real-Time Vehicle Theft and Vandalism Detection Using Computer Vision | VVIT, Dept. of AI & DS, Batch A9.
2. **Problem Statement & Motivation:** Limitations of passive CCTV and 2D pixel distance false alarms in parking lots.
3. **Objectives & Ethical Design:** Real-time monitoring, false-alarm suppression, human-in-the-loop review, no biased profiling.
4. **System Architecture:** End-to-end pipeline diagram (YOLO11 -> ByteTrack -> Spatial Verification -> Temporal State Machine -> FastAPI + React).
5. **Datasets & Preparation:** VIRAT Release 2.0 & MEVA sources, 6-class YOLO mapping, scene-level 70/15/15 split, deduplication.
6. **Object Detection & Multi-Object Tracking:** YOLO11n/11s, COCO remapping, Kalman + ByteTrack two-stage matching, StrongSORT/OC-SORT-inspired recovery, parked vehicle classifier.
7. **Three Spatial Strategies (Core Innovation):** Fixed 2D vs Adaptive Perspective vs Intel DPT-Large 3D Depth Verification + depth caching.
8. **Temporal Activity Engine & Alerting:** Real-time state machine (`NORMAL -> PROXIMITY -> LOITERING -> INTERACTION_REVIEW -> ALERT`), snapshots/clips, SQLite & WebSockets.
9. **Full-Stack Web Dashboard Demo:** Live screenshots/walkthrough of the 10-page dark-theme React dashboard.
10. **Experimental Evaluation & Results:** Measured Precision, Recall, F1, FPS, confusion matrices, and comparison against abstract reference benchmarks.
11. **Testing & Verification:** Pytest unit/integration results, end-to-end sample video validation, hardware specs.
12. **Limitations, Future Scope & References:** Action classifier roadmap, multi-camera ReID, edge TensorRT deployment, academic citations.
