"""Method C helper: Monocular relative depth estimation using Intel/dpt-large with caching."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from computer_vision.detector import resolve_device

logger = logging.getLogger(__name__)


class MonocularDepthEstimator:
    """Relative depth estimator powered by Intel/dpt-large with frame-interval caching.

    Note: Intel/dpt-large outputs affine-invariant inverse relative depth (higher values =
    closer to the camera, lower values = farther). Without metric camera extrinsics or LiDAR
    calibration, values are normalized to relative [0.0, 1.0] depth scores rather than meters.
    """

    def __init__(
        self,
        model_id: str = "Intel/dpt-large",
        local_model_dir: str | Path = "models/dpt-large",
        device: str = "auto",
        inference_interval: int = 5,
        roi_shrink: float = 0.20,
    ) -> None:
        self.model_id = model_id
        self.local_model_dir = Path(local_model_dir)
        self.device = resolve_device(device)
        self.inference_interval = max(1, int(inference_interval))
        self.roi_shrink = min(0.4, max(0.0, float(roi_shrink)))

        self._processor = None
        self._model = None
        self._cached_depth_map: np.ndarray | None = None
        self._cached_colormap: np.ndarray | None = None
        self._cached_frame_shape: tuple[int, int] | None = None
        self._last_infer_frame: int = -10**6
        self.last_latency_ms: float = 0.0

    def ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        from transformers import DPTForDepthEstimation, DPTImageProcessor

        source = (
            str(self.local_model_dir)
            if (self.local_model_dir / "config.json").exists()
            else self.model_id
        )
        logger.info("Loading Intel DPT-Large depth model from '%s' on '%s'...", source, self.device)
        self._processor = DPTImageProcessor.from_pretrained(source)
        self._model = DPTForDepthEstimation.from_pretrained(source)
        self._model.to(self.device)
        self._model.eval()
        logger.info("Intel DPT-Large loaded successfully.")

    def invalidate_cache(self) -> None:
        self._cached_depth_map = None
        self._cached_colormap = None
        self._last_infer_frame = -10**6

    def estimate_depth_map(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        force: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Return (normalized_depth_map [H, W] in [0, 1], colorized_bgr, latency_ms, used_cache).

        Higher normalized values represent closer surfaces (higher inverse relative depth).
        """
        h, w = frame_bgr.shape[:2]
        cache_valid = (
            not force
            and self._cached_depth_map is not None
            and self._cached_frame_shape == (h, w)
            and (frame_index - self._last_infer_frame) < self.inference_interval
        )
        if cache_valid and self._cached_depth_map is not None and self._cached_colormap is not None:
            return self._cached_depth_map, self._cached_colormap, 0.0, True

        self.ensure_loaded()
        assert self._processor is not None and self._model is not None

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self._processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            predicted_depth = outputs.predicted_depth
            prediction = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            raw_depth = prediction.detach().cpu().numpy().astype(np.float32)

        # Robust percentile normalization to [0.0, 1.0] to limit sky/outlier distortion
        p_low, p_high = np.percentile(raw_depth, [2.0, 98.0])
        denom = max(float(p_high - p_low), 1e-6)
        norm_depth = np.clip((raw_depth - p_low) / denom, 0.0, 1.0).astype(np.float32)

        depth_uint8 = (norm_depth * 255.0).astype(np.uint8)
        colormap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)

        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self._cached_depth_map = norm_depth
        self._cached_colormap = colormap
        self._cached_frame_shape = (h, w)
        self._last_infer_frame = frame_index

        return norm_depth, colormap, self.last_latency_ms, False

    def sample_object_depth(
        self,
        depth_map: np.ndarray,
        bbox: tuple[float, float, float, float],
        is_person: bool = False,
    ) -> tuple[float | None, float]:
        """Sample robust median relative depth and IQR inside a shrunk central ROI."""
        h, w = depth_map.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        pad_x = bw * self.roi_shrink
        if is_person:
            # Focus on torso/core (20% to 75% vertical) to avoid sky or ground bleed
            rx1 = int(max(0, min(w - 1, round(x1 + pad_x))))
            rx2 = int(max(rx1 + 1, min(w, round(x2 - pad_x))))
            ry1 = int(max(0, min(h - 1, round(y1 + bh * 0.20))))
            ry2 = int(max(ry1 + 1, min(h, round(y1 + bh * 0.75))))
        else:
            pad_y = bh * self.roi_shrink
            rx1 = int(max(0, min(w - 1, round(x1 + pad_x))))
            rx2 = int(max(rx1 + 1, min(w, round(x2 - pad_x))))
            ry1 = int(max(0, min(h - 1, round(y1 + pad_y))))
            ry2 = int(max(ry1 + 1, min(h, round(y2 - pad_y))))

        patch = depth_map[ry1:ry2, rx1:rx2]
        if patch.size == 0:
            return None, 0.0

        q25, med, q75 = np.percentile(patch, [25.0, 50.0, 75.0])
        return float(med), float(q75 - q25)

    def release(self) -> None:
        self._model = None
        self._processor = None
        self.invalidate_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
