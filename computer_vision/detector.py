"""YOLO11 object detector with CUDA/CPU auto-detection and custom class remapping."""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent.parent / "configs" / ".ultralytics"),
)

import numpy as np
import torch

from computer_vision.types import (
    COCO_TARGET_IDS,
    COCO_TO_CUSTOM_CLASS_ID,
    CUSTOM_CLASS_NAMES,
    Detection,
)

logger = logging.getLogger(__name__)


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve compute device ('cuda' or 'cpu') safely."""
    req = (requested_device or "auto").strip().lower()
    if req == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA requested but not available; falling back to CPU.")
        return "cpu"
    if req == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_hardware_info() -> dict:
    """Inspect active PyTorch/CUDA hardware configuration."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    return {
        "cuda_available": cuda_available,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "device_name": device_name,
        "torch_version": torch.__version__,
    }


class YOLO11Detector:
    """Wrapper around Ultralytics YOLO11 supporting pretrained COCO and custom 6-class weights."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n.pt",
        custom_model_path: str | Path | None = "models/best.pt",
        use_custom_if_available: bool = False,
        device: str = "auto",
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.50,
        imgsz: int = 640,
    ) -> None:
        self.device = resolve_device(device)
        self.confidence_threshold = max(0.05, min(0.95, float(confidence_threshold)))
        self.iou_threshold = max(0.10, min(0.95, float(iou_threshold)))
        self.imgsz = max(256, min(1280, int(imgsz)))

        selected_path = Path(model_path)
        if use_custom_if_available and custom_model_path:
            custom_p = Path(custom_model_path)
            if custom_p.exists() and custom_p.stat().st_size > 100_000:
                selected_path = custom_p

        self.model_path = selected_path
        self._model = None
        self._is_coco_model = True
        self._class_remap: dict[int, int] = dict(COCO_TO_CUSTOM_CLASS_ID)
        self._target_model_cls_ids: list[int] = list(COCO_TARGET_IDS)
        self._raw_names: dict[int, str] = {}
        self._fps_window: deque[float] = deque(maxlen=30)
        self.last_inference_ms: float = 0.0

        self.load_model(selected_path)

    def load_model(self, model_path: str | Path) -> None:
        from ultralytics import YOLO

        path_obj = Path(model_path)
        fallback_path = Path("models/yolo11n.pt")
        try:
            if not path_obj.exists():
                path_obj.parent.mkdir(parents=True, exist_ok=True)
                logger.info("Model %s not found locally; loading via Ultralytics (%s)", path_obj, path_obj.name)
            model = YOLO(str(path_obj))
        except Exception as exc:
            if path_obj != fallback_path:
                logger.warning("Failed loading '%s' (%s); falling back to '%s'.", path_obj, exc, fallback_path)
                path_obj = fallback_path
                model = YOLO(str(fallback_path))
            else:
                raise

        self._model = model
        self.model_path = path_obj

        raw_names = getattr(model, "names", {}) or {}
        if isinstance(raw_names, list):
            names = {idx: str(val) for idx, val in enumerate(raw_names)}
        else:
            names = {int(k): str(v) for k, v in dict(raw_names).items()}
        self._raw_names = names

        name_to_custom = {v.lower(): k for k, v in CUSTOM_CLASS_NAMES.items()}
        # Common synonyms (e.g. motorbike -> motorcycle)
        name_to_custom["motorbike"] = 2

        if len(names) == len(CUSTOM_CLASS_NAMES) and all(
            str(names.get(idx, "")).lower() == CUSTOM_CLASS_NAMES[idx]
            for idx in CUSTOM_CLASS_NAMES
        ):
            self._is_coco_model = False
            self._class_remap = {idx: idx for idx in CUSTOM_CLASS_NAMES}
            self._target_model_cls_ids = sorted(CUSTOM_CLASS_NAMES.keys())
        else:
            self._is_coco_model = True
            dynamic_map: dict[int, int] = {}
            for raw_id, raw_label in names.items():
                norm = raw_label.strip().lower()
                if norm in name_to_custom:
                    dynamic_map[int(raw_id)] = name_to_custom[norm]
            self._class_remap = dynamic_map if dynamic_map else dict(COCO_TO_CUSTOM_CLASS_ID)
            self._target_model_cls_ids = sorted(self._class_remap.keys())

        logger.info(
            "Loaded YOLO11 model '%s' on device='%s' (mode=%s, classes=%d)",
            self.model_path,
            self.device,
            "Custom 6-Class" if not self._is_coco_model else "Metadata Remap",
            len(self._target_model_cls_ids),
        )

    def set_thresholds(
        self,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> None:
        if confidence is not None:
            self.confidence_threshold = max(0.05, min(0.95, float(confidence)))
        if iou is not None:
            self.iou_threshold = max(0.10, min(0.95, float(iou)))
        if imgsz is not None:
            self.imgsz = max(256, min(1280, int(imgsz)))

    def model_info(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "model_name": Path(self.model_path).name,
            "model_type": "Custom 6-Class" if not self._is_coco_model else "COCO Pretrained Remap",
            "device": self.device,
            "imgsz": self.imgsz,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "tracked_classes": dict(CUSTOM_CLASS_NAMES),
        }

    def switch_device(self, device: str) -> str:
        self.device = resolve_device(device)
        return self.device

    @property
    def current_fps(self) -> float:
        if not self._fps_window:
            return 0.0
        avg_dt = sum(self._fps_window) / len(self._fps_window)
        return 1.0 / avg_dt if avg_dt > 1e-6 else 0.0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLO11 inference on a BGR OpenCV frame and return mapped Detection objects."""
        if self._model is None:
            raise RuntimeError("YOLO11 model is not loaded.")
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return []

        h_img, w_img = frame.shape[:2]
        t0 = time.perf_counter()
        predict_kwargs = {
            "source": frame,
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "device": self.device,
            "classes": self._target_model_cls_ids,
            "verbose": False,
        }

        results = self._model.predict(**predict_kwargs)
        elapsed = time.perf_counter() - t0
        self.last_inference_ms = elapsed * 1000.0
        self._fps_window.append(max(elapsed, 1e-4))

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for xyxy, conf, raw_cls in zip(xyxy_arr, conf_arr, cls_arr):
            custom_cls = self._class_remap.get(int(raw_cls))
            if custom_cls is None or custom_cls not in CUSTOM_CLASS_NAMES:
                continue

            x1, y1, x2, y2 = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                continue
            x1 = max(0.0, min(float(w_img), x1))
            y1 = max(0.0, min(float(h_img), y1))
            x2 = max(0.0, min(float(w_img), x2))
            y2 = max(0.0, min(float(h_img), y2))
            if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
                continue

            conf_val = float(conf)
            if not math.isfinite(conf_val):
                continue

            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=custom_cls,
                    class_name=CUSTOM_CLASS_NAMES[custom_cls],
                    confidence=conf_val,
                )
            )

        return detections

    def release(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
