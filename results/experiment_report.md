# Experimental Evaluation Report — VEHICLE GUARD AI

- **Generated At:** 2026-12-15T15:25:37.039556+00:00
- **Hardware:** CPU (Windows-10-10.0.26300-SP0, 15.28 GB RAM)
- **Detector:** `yolo11s.pt` (conf=0.25)
- **Evaluated Held-Out Test Frames:** 120

## Object Detection Evaluation (Held-Out Test Split)
- Status: Exact IoU>=0.50 AP computed on held-out test split with unified 6-class mapping.
- mAP@50: `0.1128` | mAP@50-95: `N/A`

## Spatial Proximity Strategies (Measured Independently)
| Strategy | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | Avg FPS | FA Reduction |
|---|---|---|---|---|---|---|---|---|---|---|
| Fixed 2D Euclidean | 30 | 31 | 29 | 30 | 0.4918 | 0.5000 | 0.4959 | 0.4917 | 4.35 | 0.0% |
| Adaptive Perspective | 19 | 11 | 49 | 41 | 0.6333 | 0.3167 | 0.4222 | 0.5667 | 4.35 | 64.5% |
| 3D Depth Verification | 19 | 11 | 49 | 41 | 0.6333 | 0.3167 | 0.4222 | 0.5667 | 0.60 | 64.5% |

## Reported Limitations
- Single-frame spatial evaluation excludes temporal duration gating (3s-20s loitering filter), so brief walking-past-car moments count as single-frame proximity.
