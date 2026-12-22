# Module Descriptions and Algorithm Explanations

## 1. Computer Vision Modules (`computer_vision/`)

### `detector.py` — YOLO11 Object Detection
- Wraps `ultralytics.YOLO` supporting `yolo11n.pt`, `yolo11s.pt`, and fine-tuned `models/best.pt`.
- Automatically detects whether loaded weights use 80-class COCO indices or the project's custom 6-class schema (`0: person`, `1: car`, `2: motorcycle`, `3: truck`, `4: bus`, `5: bicycle`) and applies exact remapping (`{0:0, 2:1, 3:2, 7:3, 5:4, 1:5}`).
- Automatically selects CUDA GPU when available with graceful CPU fallback.

### `tracker.py` — ByteTrack + StrongSORT/OC-SORT-Inspired Tracking
- **Kalman Filtering:** 8-state constant-velocity Kalman filter `(cx, cy, aspect_ratio, height, vx, vy, va, vh)` parameterized by real elapsed `dt`.
- **ByteTrack Two-Stage Association:**
  1. High-confidence detections (`conf >= 0.45`) match active tracks first via Hungarian assignment (`scipy.optimize.linear_sum_assignment`).
  2. Low-confidence detections (`0.15 <= conf < 0.45`) recover partially occluded active tracks via IoU matching.
- **StrongSORT-Inspired Appearance Association:** Normalized 2D HSV histograms updated via Exponential Moving Average (`alpha = 0.85`) fused into the cost matrix `(1 - w) * (1 - IoU) + w * cosine_dist`.
- **OC-SORT-Inspired Observation-Centric Recovery:** Retains last observed bounding boxes and linearly interpolates virtual steps across occlusion gaps, plus velocity-direction consistency gating when recovering lost tracks.
- *Implementation honesty note:* These components implement the core mathematical mechanisms inspired by StrongSORT and OC-SORT cleanly without external tracker dependencies.

### `parked_vehicle.py` — Parked Vehicle Identification
- Monitors each vehicle's trajectory over a sliding window (`parked_window_sec`, default 4.0s).
- Computes net displacement and maximum excursion normalized by vehicle bounding-box diagonal (`disp / diag`). Vehicles remaining below `0.15` across the observation window are tagged `[PARKED]`.

### Three Spatial Analysis Strategies

1. **Method A (`fixed_distance.py`) — Fixed 2D Euclidean Thresholding:**
   $$d_{\text{2D}} = \sqrt{(p_x - v_x)^2 + (p_y - v_y)^2}$$
   between person and vehicle bottom-center ground-contact points `(cx, y2)`. Triggers proximity when $d_{\text{2D}} \le T_{\text{fixed}}$. Sensitive to perspective scale differences across depth.

2. **Method B (`adaptive_perspective.py`) — Adaptive Perspective Thresholding:**
   - Computes shortest distance from person ground foot-point `(p_cx, p_y2)` to the vehicle's ground footprint strip `[v_x1, v_x2] x [v_y2 - 0.22*v_h, v_y2]`.
   - Estimates local characteristic pixel scale $L_{\text{local}}$ from apparent object dimensions and vertical image coordinate $y_2 / H$.
   - Rejects distant background overlaps when vertical ground-plane separation $|p_{y2} - v_{y2}|$ and object scale discrepancy indicate distinct depth planes.
   - Optionally projects coordinates through a 3x3 RANSAC ground-plane homography $H$ when 4+ reference points are calibrated.

3. **Method C (`depth_estimation.py`, `depth_verification.py`) — 3D Depth Verification:**
   - Runs `Intel/dpt-large` at configurable frame intervals (`depth_interval_frames`, default 5) with intermediate depth caching.
   - Normalizes inverse relative depth robustly using 2nd–98th percentiles to `[0.0, 1.0]`.
   - Samples **median** relative depth inside shrunk object ROIs (`20%` inset; torso crop for pedestrians) to avoid background edge bleed.
   - Combines adaptive 2D footprint proximity with relative depth consistency $|d_{\text{person}} - d_{\text{vehicle}}| \le \Delta d_{\text{thresh}}$.

### `activity_detector.py` — Temporal Event Engine
- Tracks elapsed real video timestamps per `(person_id, vehicle_id)` pair near parked vehicles.
- Transitions through `NORMAL` (Green), `PROXIMITY` (Yellow, >=3s), `LOITERING` (Orange, >=10s), and `INTERACTION_REVIEW` / `ALERT` (Red, >=20s or >=3 repeated approaches in 45s).
- Enforces departure hysteresis (`2.0s`) and duplicate-suppression alert cooldown (`30.0s`).
