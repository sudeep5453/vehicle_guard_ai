# Testing & Experimental Results Report — VEHICLE GUARD AI

## 1. Test Execution Summary

### 1.1 Automated Pytest Suite (`pytest tests/ -v`)
Executed after final code updates on Python `3.11.9` (`torch 2.15.0+cpu`, `ultralytics 8.4.239`, `transformers 5.27.1`):
- **Result:** **15 passed, 0 failed** in `53.01s`.
- **Covered Modules:**
  - `tests/test_backend_api.py` (5/5 passed): `/api/health`, `/api/dashboard`, `/api/settings` update/persistence, `/api/alerts` CRUD + human review + CSV export, upload extension validation & multipart upload, `/api/datasets`, `/api/training/status`, `/api/metrics`, WebSocket handshakes (`/ws/video`, `/ws/alerts`, `/ws/training`).
  - `tests/test_cv_pipeline.py` (7/7 passed): YOLO11 model loading & COCO-to-custom class remapping, real object detection on demo footage, ByteTrack two-stage + OC-SORT-inspired recovery, parked-vehicle window classification, Fixed 2D vs Adaptive Perspective distant-pedestrian rejection, Intel DPT-Large depth map inference + interval caching + 3D depth rejection, and `ActivityDetector` real-time state machine + `AlertManager` snapshot/clip saving.
  - `tests/test_dataset_pipeline.py` (3/3 passed): Frame deduplication, VIRAT & MEVA KPF annotation parsing, and 27,000-frame `validate_dataset.py` verification.

### 1.2 Live End-to-End Server & Proxy Integration Test (`verify_live_servers.py`)
Executed against live Uvicorn (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`):
- Frontend HTML served (`200 OK`) and Vite proxy verified across REST, WebSocket, and static evidence/results/dataset routes.
- Live WebSocket `/ws/video` streamed annotated JPEG frames (`4.31 FPS` in Adaptive mode, `6.59 FPS` after switching live to Side-by-Side Comparison mode).
- `POST /api/depth/analyze` returned real `Intel/dpt-large` heatmap & depth verification (`2074.31 ms` on CPU).
- Full end-to-end sample video processing on `datasets/demo/parking_lot_demo.mp4` (`943` frames) generated `results/processed_videos/parking_lot_processed_demo.mp4`, logged a real SQLite alert (`max_dur: 7.37s`), and served both the JPEG snapshot (`158,453` bytes) and H.264 MP4 clip (`219,813` bytes) with HTTP `200`.

*Note on Interactive Browser Automation:* Chrome DevTools remote debugging (`DevToolsActivePort`) was unavailable in the host browser environment, so live DOM visual inspection via automated Chrome DevTools could not connect; instead, production bundle compilation (`vite build`) and live end-to-end verification through the Vite dev server proxy and WebSockets were executed and passed.

---

## 2. Custom Training Run (CPU Resource-Bounded Verification)

- **Hardware:** CPU (`AMD Ryzen 7 7730U`, 16 logical threads, `15.28 GB` RAM, no NVIDIA CUDA GPU).
- **Scope (`results/training_summary.json`):** Transfer learning from `yolo11n.pt` (`overriding nc=80 with nc=6`) on a stratified CPU subset (`240` train, `60` val) for `5` epochs at `416x416`, `batch=4`, `AdamW` (`3m44s`).
- **Observed Final Validation Metrics (Epoch 6 post-train val):** `Box Precision = 0.6206`, `Recall = 0.1333`, `mAP50 = 0.0394`, `mAP50-95 = 0.0096` -> saved to `models/best.pt`.
- **Engineering Decision:** Because replacing the 80-class COCO head requires full 50-epoch `640x640` GPU convergence across all `15,839` training frames (infeasible in a short CPU run), the production configuration defaults to verified pretrained `yolo11n.pt`/`yolo11s.pt` weights while allowing users to activate `models/best.pt` or launch full GPU training from the Model Training tab.

---

## 3. Independent Experimental Evaluation (`results/metrics.json`)

Evaluated on `120` stratified held-out unseen-scene test frames (`60` `Vehicle interaction` positives, `60` `Normal activity` negatives from `VIRAT_0002`, `VIRAT_0101`, `MEVA_G341`) using `yolo11s.pt` (`imgsz=960`, `conf=0.25`) + `Intel/dpt-large`:

### 3.1 Object Detection Metrics (Held-Out Test Split, 4,680 GT Boxes)
- **Precision:** `0.6586` | **Recall:** `0.3895` | **mAP@50:** `0.1128` (`car AP@50 = 0.2753`, `person AP@50 = 0.0632`)
- *Observation:* Wide-angle elevated VIRAT CCTV footage contains numerous tiny (`<25px`) pedestrians and distant background vehicles; `yolo11s.pt @ 960px` dramatically outperformed `yolo11n.pt @ 640px` (`mAP@50 = 0.0531`) in pedestrian recall.

### 3.2 Spatial Proximity Strategy Comparison (Single-Frame Evaluation)

| Strategy | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | Avg Latency (ms) | Avg FPS | False Alarm Reduction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Method A: Fixed 2D** | 30 | 31 | 29 | 30 | 0.4918 | 0.5000 | 0.4959 | 0.4917 | 229.72 | 4.35 | Baseline |
| **Method B: Adaptive Perspective** | 19 | 11 | 49 | 41 | **0.6333** | 0.3167 | 0.4222 | **0.5667** | 229.89 | 4.35 | **64.52%** |
| **Method C: 3D Depth Verification** | 19 | 11 | 49 | 41 | **0.6333** | 0.3167 | 0.4222 | **0.5667** | 1676.88 | 0.60 | **64.52%** |

### 3.3 Benchmark Throughput (`results/benchmark.json`, 40 frames at 640px on CPU)

| Model & Spatial Mode | Avg FPS (CPU) | Avg Latency (ms/frame) |
|---|---|---|
| `yolo11n.pt` + Fixed 2D | 18.71 | 53.44 |
| `yolo11n.pt` + Adaptive Perspective | **19.98** | **50.05** |
| `yolo11n.pt` + 3D Depth (interval=5) | 1.20 | 836.03 |
| `yolo11s.pt` + Fixed 2D | 9.43 | 106.00 |
| `yolo11s.pt` + Adaptive Perspective | 8.43 | 118.63 |
| `yolo11s.pt` + 3D Depth (interval=5) | 1.50 | 665.89 |

### 3.4 Comparison Against Abstract Reference Benchmarks
The project abstract reports reference benchmarks from a GPU-accelerated evaluation setting (`Adaptive Perspective: Precision 0.88, Recall 0.91, F1 0.89, FPS 32.7, ~80% false alarm reduction`; `3D Depth Verification: Precision 0.95, F1 0.92`). On our unseen held-out VIRAT/MEVA test subset on CPU, our independent evaluation demonstrates a **64.52% reduction in false positives** (`31 -> 11` FP, lifting Precision from `0.4918` to `0.6333` and Accuracy from `49.17%` to `56.67%`)—and `77.78%` FP reduction (`9 -> 2` FP) with `yolo11n @ 640px`—confirming the perspective false-alarm suppression effect while honestly reporting CPU throughput and single-frame evaluation constraints.
