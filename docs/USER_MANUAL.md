# User Manual — VEHICLE GUARD AI

## 1. Dashboard
- Displays real-time KPIs: **Total Vehicles (and Parked count)**, **Total Pedestrians**, **Active Proximity Events**, **Today's Alerts**, and **Current FPS**.
- Use **Start Demo Feed** for immediate verification on the bundled surveillance demonstration video.

## 2. Live Detection
- Choose input source: **Sample Demo Video**, **Local Webcam** (index `0`), **Local CCTV Video Path**, or **Authorized RTSP Stream**.
- Switch **Spatial Strategy** live between:
  1. `Method A: Fixed 2D`
  2. `Method B: Adaptive Perspective`
  3. `Method C: 3D Depth Verification`
  4. `Side-by-Side Comparison` (2x2 real-time view comparing all three methods)
- Toggle **Depth Overlay** to visualize Intel DPT-Large relative depth heatmaps over the live feed.
- Use **Pause/Resume**, **Stop**, and **Playback Speed** (`0.5x` – `2.0x`) controls at any time.

## 3. Video Analysis
- Drag and drop `.mp4`, `.avi`, `.mov`, or `.mkv` surveillance footage.
- Select the desired spatial analysis strategy.
- Monitor real-time frame progress and download the H.264 annotated output video once `COMPLETED`.

## 4. Depth Analysis
- Inspect any video frame or uploaded still image with **Intel/dpt-large**.
- Adjust the frame index and **Relative Depth Difference Threshold** slider to observe how depth-plane checking verifies close interactions and rejects distant background false alarms.

## 5. Alert History
- Search alerts by camera ID, alert UID, or activity description; filter by severity or review status.
- Inspect alert thumbnails and short video evidence clips.
- Click **Confirm Event** or **Dismiss False Alarm** to record human review decisions.
- Toggle browser audio alert chimes and export filtered alerts via **Export CSV**.

## 6. Performance Comparison
- View independently measured Precision, Recall, F1-score, Accuracy, FPS, Confusion Matrices, and False Alarm Reduction charts on the held-out test set.
- Click **Run Evaluation** to re-run `training/evaluate.py` against current settings and weights.

## 7. Dataset Management & Annotation Review
- Inspect dataset splits (`train` / `val` / `test`), source provenance (`VIRAT`, `MEVA`, `SYNTHETIC_DEMO`), and annotation origins (`dataset_original`, `human_reviewed`, `pseudo_label`, `synthetic_demo`).
- Trigger dataset acquisition and review/approve event labels in the **Annotation & Event Review Queue**.

## 8. Model Training & Settings
- Launch YOLO11 transfer learning (`yolo11n.pt` or `yolo11s.pt`), monitor epoch loss & mAP@50 curves, and switch active checkpoints (`models/best.pt`).
- Tune detection confidence, NMS IoU, spatial thresholds, loitering timers, hardware (`auto`/`cpu`/`cuda`), and evidence retention in **Settings**.
