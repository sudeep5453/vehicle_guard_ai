"""Temporal pose-sequence action recognition pipeline with honest availability gating.

Inspects for a human-validated temporal action model checkpoint (`models/action_classifier.pt` +
`models/action_classifier_meta.json`). When no validated training dataset/model exists, marks
the learned classifier explicitly as UNAVAILABLE and never fabricates action predictions.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

ACTION_CLASSES: list[str] = [
    "Normal parking",
    "Walking past",
    "Vehicle approach",
    "Motorcycle mounting",
    "Motorcycle dismounting",
    "Vehicle interaction",
    "Repeated interaction",
    "Possible start attempt",
    "Vehicle pushing",
    "Suspected tampering",
    "Suspected vandalism",
]


class PoseSequenceGRUClassifier(nn.Module):
    """Lightweight bidirectional GRU over 38-dim normalized pose keypoint trajectories."""

    def __init__(self, input_dim: int = 38, hidden_dim: int = 64, num_layers: int = 2, num_classes: int = len(ACTION_CLASSES)) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pooled = out.mean(dim=1)
        return self.head(pooled)


class TemporalActionClassifier:
    """Wrapper gating learned temporal action inference strictly on validated model artifacts."""

    def __init__(
        self,
        checkpoint_path: str | Path = "models/action_classifier.pt",
        meta_path: str | Path = "models/action_classifier_meta.json",
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.meta_path = Path(meta_path)
        self.device = device
        self.available = False
        self.status = "UNAVAILABLE"
        self.reason = (
            "No validated action recognition model trained yet "
            "(VIRAT/MEVA datasets lack theft/tampering pose sequence ground truth); "
            "observable behavioral rules & multi-frame YOLO11-Pose cues are active."
        )
        self.metadata: dict[str, Any] = {}
        self._model: PoseSequenceGRUClassifier | None = None
        self._try_load()

    def _try_load(self) -> None:
        if not self.checkpoint_path.exists() or not self.meta_path.exists():
            return
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not meta.get("validated", False):
                self.reason = "Action classifier checkpoint exists but is marked unvalidated; fallback to observable rules."
                return
            classes = meta.get("classes", ACTION_CLASSES)
            model = PoseSequenceGRUClassifier(
                input_dim=int(meta.get("input_dim", 38)),
                hidden_dim=int(meta.get("hidden_dim", 64)),
                num_classes=len(classes),
            )
            state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self._model = model
            self.metadata = meta
            self.available = True
            self.status = "AVAILABLE"
            self.reason = f"Validated GRU pose-sequence classifier loaded ({meta.get('architecture', 'PoseSequenceGRU')})."
            logger.info(self.reason)
        except Exception as exc:
            self.available = False
            self.status = "UNAVAILABLE"
            self.reason = f"Failed loading action classifier ({exc}); using observable behavioral rules."
            self._model = None

    def get_status(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "status": self.status,
            "reason": self.reason,
            "supported_classes": ACTION_CLASSES,
            "metadata": self.metadata if self.available else {},
        }

    def predict(self, pose_seq: np.ndarray | None) -> dict[str, Any]:
        """Classify a temporal [T, 38] pose sequence ONLY if a validated model is available."""
        if not self.available or self._model is None:
            return {
                "available": False,
                "status": "UNAVAILABLE",
                "predicted_class": None,
                "confidence": None,
                "reason": self.reason,
            }
        if pose_seq is None or pose_seq.ndim != 2 or pose_seq.shape[0] < 4:
            return {
                "available": True,
                "status": "INSUFFICIENT_FRAMES",
                "predicted_class": None,
                "confidence": None,
            }
        classes = self.metadata.get("classes", ACTION_CLASSES)
        with torch.no_grad():
            tensor = torch.from_numpy(pose_seq).float().unsqueeze(0).to(self.device)
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        best_idx = int(np.argmax(probs))
        return {
            "available": True,
            "status": "PREDICTED",
            "predicted_class": classes[best_idx],
            "confidence": round(float(probs[best_idx]), 3),
        }
