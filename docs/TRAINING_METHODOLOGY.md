# Training Methodology — VEHICLE GUARD AI

## 1. Dataset Preparation & Splitting
- **Sources:** VIRAT Release 2.0 Ground Camera Data and MEVA Public Outdoor Surveillance Clips.
- **Custom 6-Class Mapping:** `0: person`, `1: car`, `2: motorcycle`, `3: truck`, `4: bus`, `5: bicycle`.
- **Leakage Prevention:** Frames are grouped by camera/scene identifier (`VIRAT_S_XXXX` or MEVA camera `GXXX`) before splitting `70%` train, `15%` validation, and `15%` test.
- **Deduplication & Integrity:** Perceptual dHash and MD5 deduplication plus OpenCV decode checks ensure corrupt and identical frames are excluded.

## 2. Transfer Learning Configuration (`training/train.py`)
- **Base Checkpoints:** Pretrained `yolo11n.pt` (lightweight, high FPS) and `yolo11s.pt` (higher capacity).
- **Default Hyperparameters:**
  - Epochs: `50` (early stopping `patience = 10`)
  - Image Size: `640 x 640`
  - Batch Size: Automatically tuned to GPU VRAM / available system RAM (`auto`)
  - Optimizer: `AdamW`
  - Seed: `42`
  - Augmentation: Ultralytics Mosaic, HSV color jitter, horizontal flip, and scale/translate augmentation.
- **Output:** Best validation checkpoint saved to `models/best.pt`, with per-epoch training loss and mAP curves logged to `results/charts/training_loss.png`.

## 3. Independent Evaluation (`training/evaluate.py`)
- Separates **Object Detection mAP** (`model.val(split='test')`) from **Spatial Proximity Evaluation** (TP, FP, TN, FN, Precision, Recall, F1, Accuracy, FPS, False Alarms/Hour, False Alarm Reduction %).
- Compares measured metrics side-by-side with literature reference figures from the project abstract without fabricating or tuning values to force agreement.
