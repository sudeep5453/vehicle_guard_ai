# VEHICLE GUARD AI — Measured Performance & Evaluation Report

**Measured Host Hardware (Current Machine):**
- **CPU:** AMD Ryzen 7 7730U (16 logical threads)
- **RAM:** 15.28 GB
- **GPU / CUDA:** None (`cuda_available: false`, `torch 2.15.0+cpu`)
- **OS:** Windows 10/11 (`10.0.26300`)

---

## 1. Live Pipeline Measurements (Measured via WebSockets & Telemetry)

Measured via `scratch/live_e2e_probe.py` against the live FastAPI backend (`127.0.0.1:8000`) and Vite frontend proxy (`127.0.0.1:5173`):

| Workload Profile | Source | Duration Measured | Capture FPS | Processing FPS | Display FPS | YOLO Inference (ms) | End-to-End (ms) | Dropped Frames | Avg CPU % | Unique Vehicles |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low End** (`yolo11n.pt`, `416px`, `frame_skip=2`, `adaptive_perspective`) | `datasets/demo/parking_lot_demo.mp4` | 22.2s | 24.26 | **25.27** | 20.06 | **34.43 ms** | 146.54 ms | 0 | 48.6% | 9 |
| **Balanced** (`yolo11n.pt`, `640px`, `frame_skip=1`, `adaptive_perspective`) | `datasets/demo/parking_lot_demo.mp4` | 40.6s | 20.59 | **19.89** | 17.31 | **46.01 ms** | 192.65 ms | 0 | 53.3% | 13 |
| **Live Physical Webcam** (`webcam-0`, `CAP_DSHOW`, `640x480`) | Host Camera `#0` | 8 frames sampled | — | **8.20** | — | **94.68 ms** | — | 0 | — | 0 (indoor test) |

**Memory Behavior (CPU Process RSS):**
- **Low End (`22.2s`):** Started `418.0 MB` -> Ended `586.9 MB` (as bounded `AlertManager` 90-frame ring buffer populated).
- **Balanced (`40.6s`):** Started `412.1 MB` -> Ended `604.6 MB`.

> **CPU Hardware Optimization Guidance:** On CPU-only laptops, `Balanced` (`19.89 FPS`) and `Low End` (`25.27 FPS`) maintain smooth real-time throughput cleanly, whereas continuous `Intel/dpt-large` CPU depth estimation is significantly heavier (`~1676.9 ms` avg spatial step latency below) and is therefore lazily loaded only on demand (`depth_verification`, `comparison`, or Depth Analysis frame inspection).

---

## 2. Offline Evaluation Results (`results/metrics.json`, 120 Held-Out Samples, Seed 42)

Measured independently via `training/evaluate.py` using `yolo11s.pt` (`conf=0.25`) + `Intel/dpt-large` on CPU:

### 2.1 Object Detection Metrics
- **Evaluated Images:** 120 (`4,680` ground-truth boxes across unified 6-class dataset)
- **Precision:** `0.6586`
- **Recall:** `0.3895`
- **mAP@50:** `0.1128` (`person: 0.0632`, `car: 0.2753`, `bicycle: 0.0`)

### 2.2 Spatial Strategy Comparison (Single-Frame Evaluation)

| Strategy | TP | FP | TN | FN | Precision | Recall | F1-Score | Accuracy | Avg Latency (ms) | Avg FPS | False Alarms / Hr | False Alarm Reduction vs Fixed 2D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed 2D Euclidean** (Baseline) | 30 | 31 | 29 | 30 | 0.4918 | 0.5000 | 0.4959 | 0.4917 | 229.72 | 4.35 | 4650.0 | Baseline |
| **Adaptive Perspective** | 19 | 11 | 49 | 41 | 0.6333 | 0.3167 | 0.4222 | 0.5667 | 229.89 | 4.35 | 1650.0 | **64.52%** |
| **3D Depth Verification** (`Intel/dpt-large`) | 19 | 11 | 49 | 41 | 0.6333 | 0.3167 | 0.4222 | 0.5667 | 1676.88 | 0.60 | 1650.0 | **64.52%** |

> **Important Scope Note & Supplied Abstract Reference Separation:**
> - Single-frame static image evaluation excludes the temporal duration gate (`3s–20s` loitering timer) and operates on heterogeneous held-out VIRAT/MEVA overhead surveillance views using zero-shot COCO `yolo11s.pt`.
> - Reference benchmarks cited in the supplied project abstract (Adaptive Perspective Precision `0.88`, Recall `0.91`, F1 `0.89`, FPS `32.7`, ~80% FA reduction; Depth Verification Precision `0.95`, F1 `0.92`) are stored separately in `ABSTRACT_REFERENCE_BENCHMARKS` (`backend/routes/metrics_settings.py`) and **never** substituted for measured metrics.
