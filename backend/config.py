"""Application configuration management combining YAML defaults, .env, and persisted runtime settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "default_config.yaml"
RUNTIME_SETTINGS_PATH = ROOT_DIR / "configs" / "runtime_settings.json"


def _load_yaml_defaults() -> dict[str, Any]:
    if DEFAULT_CONFIG_PATH.exists():
        with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class ConfigManager:
    """Thread-safe configuration loader and runtime settings store."""

    def __init__(self) -> None:
        self.root_dir = ROOT_DIR
        self.uploads_dir = ROOT_DIR / "uploads"
        self.evidence_dir = ROOT_DIR / "evidence"
        self.results_dir = ROOT_DIR / "results"
        self.models_dir = ROOT_DIR / "models"
        self.datasets_dir = ROOT_DIR / "datasets"

        for d in (
            self.uploads_dir,
            self.evidence_dir / "snapshots",
            self.evidence_dir / "clips",
            self.results_dir / "charts",
            self.results_dir / "processed_videos",
            self.models_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.max_upload_bytes = int(os.getenv("VG_MAX_UPLOAD_MB", "500")) * 1024 * 1024
        self.database_url = os.getenv(
            "VG_DATABASE_URL", f"sqlite:///{(ROOT_DIR / 'vehicle_guard.db').as_posix()}"
        )
        self.host = os.getenv("APP_HOST", "127.0.0.1")
        self.port = int(os.getenv("APP_PORT", "8000"))
        self.frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://127.0.0.1:5173")

        self.defaults = _load_yaml_defaults()
        self.settings = self._build_initial_settings()

    def _build_initial_settings(self) -> dict[str, Any]:
        det = self.defaults.get("detection", {})
        trk = self.defaults.get("tracking", {})
        spa = self.defaults.get("spatial", {})
        act = self.defaults.get("activity", {})
        alr = self.defaults.get("alerts", {})

        base = {
            "device": os.getenv("VG_DEVICE", det.get("device", "auto")),
            "active_model": os.getenv("VG_YOLO_MODEL", det.get("primary_model", "models/yolo11n.pt")),
            "use_custom_if_available": os.getenv("VG_USE_CUSTOM_MODEL", "false").lower() == "true",
            "confidence_threshold": float(
                os.getenv("VG_CONFIDENCE_THRESHOLD", det.get("confidence_threshold", 0.40))
            ),
            "iou_threshold": float(os.getenv("VG_IOU_THRESHOLD", det.get("iou_threshold", 0.50))),
            "imgsz": int(os.getenv("VG_IMGSZ", det.get("imgsz", 640))),
            "tracking_enabled": os.getenv("VG_TRACKING_ENABLED", "true").lower() == "true",
            "performance_profile": os.getenv("VG_PERFORMANCE_PROFILE", "balanced"),
            "frame_skip": int(os.getenv("VG_FRAME_SKIP", "1")),
            "show_boxes": True,
            "show_track_ids": True,
            "show_association_lines": True,
            "show_behavior_overlays": True,
            "pose_enabled": os.getenv("VG_POSE_ENABLED", "true").lower() == "true",
            "pose_model": os.getenv("VG_POSE_MODEL", "models/yolo11n-pose.pt"),
            "pose_min_confidence": float(os.getenv("VG_POSE_MIN_CONFIDENCE", "0.35")),
            "parking_confirmation_sec": float(os.getenv("VG_PARKING_CONFIRMATION_SEC", "5.0")),
            "person_separation_sec": float(os.getenv("VG_PERSON_SEPARATION_SEC", "2.0")),
            "other_vehicle_proximity_sec": float(os.getenv("VG_OTHER_VEHICLE_PROXIMITY_SEC", "3.0")),
            "continuous_interaction_sec": float(os.getenv("VG_CONTINUOUS_INTERACTION_SEC", "5.0")),
            "repeated_interaction_window_sec": float(os.getenv("VG_REPEATED_INTERACTION_WINDOW_SEC", "15.0")),
            "parking_zones": [],
            "spatial_mode": spa.get("mode", "adaptive_perspective"),
            "fixed_distance_px": float(
                os.getenv("VG_FIXED_DISTANCE_PX", spa.get("fixed_distance_px", 120.0))
            ),
            "adaptive_distance_ratio": float(
                os.getenv("VG_ADAPTIVE_RATIO", spa.get("adaptive_distance_ratio", 0.95))
            ),
            "depth_model_id": os.getenv("VG_DPT_MODEL", spa.get("depth_model_id", "Intel/dpt-large")),
            "depth_interval_frames": int(
                os.getenv("VG_DEPTH_INTERVAL_FRAMES", spa.get("depth_interval_frames", 5))
            ),
            "depth_diff_threshold": float(
                os.getenv("VG_DEPTH_DIFF_THRESHOLD", spa.get("depth_diff_threshold", 0.18))
            ),
            "proximity_warning_sec": float(
                os.getenv("VG_PROXIMITY_WARNING_SEC", act.get("proximity_warning_sec", 3.0))
            ),
            "loitering_warning_sec": float(
                os.getenv("VG_LOITERING_WARNING_SEC", act.get("loitering_warning_sec", 10.0))
            ),
            "extended_interaction_sec": float(
                os.getenv("VG_EXTENDED_INTERACTION_SEC", act.get("extended_interaction_sec", 20.0))
            ),
            "alert_cooldown_sec": float(
                os.getenv("VG_ALERT_COOLDOWN_SEC", act.get("alert_cooldown_sec", 30.0))
            ),
            "parked_window_sec": float(trk.get("parked_window_sec", 5.0)),
            "pre_event_sec": float(os.getenv("VG_PRE_EVENT_SEC", "10.0")),
            "post_event_sec": float(os.getenv("VG_POST_EVENT_SEC", "10.0")),
            "reconnect_max_attempts": int(os.getenv("VG_RECONNECT_MAX_ATTEMPTS", "5")),
            "reconnect_backoff_sec": float(os.getenv("VG_RECONNECT_BACKOFF_SEC", "2.0")),
            "audio_alerts_enabled": bool(alr.get("audio_enabled", True)),
            "save_snapshots": bool(alr.get("save_snapshots", True)),
            "save_clips": bool(alr.get("save_clips", True)),
            "evidence_retention_days": int(
                os.getenv("VG_EVIDENCE_RETENTION_DAYS", alr.get("retention_days", 30))
            ),
            "camera_id": "cam-01",
            "camera_source": os.getenv("VG_DEFAULT_CAMERA_SOURCE", "none"),
            "rtsp_url": os.getenv("DEFAULT_RTSP_URL", ""),
            "smtp_configured": bool(
                os.getenv("SMTP_ENABLED", "false").lower() == "true" and os.getenv("SMTP_HOST")
            ),
        }

        if RUNTIME_SETTINGS_PATH.exists():
            try:
                saved = json.loads(RUNTIME_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    base.update(saved)
            except Exception:
                pass

        return base

    @staticmethod
    def _mask_rtsp(url: str) -> str:
        import re

        return re.sub(r"(rtsp|rtsps|http|https)://[^/@\s]+@([^/\s]+)", r"\1://***@\2", str(url or ""), flags=re.IGNORECASE)

    def get_raw_rtsp_url(self) -> str:
        return str(self.settings.get("rtsp_url") or "")

    def get_settings(self, masked: bool = True) -> dict[str, Any]:
        out = dict(self.settings)
        if masked and out.get("rtsp_url"):
            out["rtsp_url"] = self._mask_rtsp(str(out["rtsp_url"]))
        return out

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        for key, value in patch.items():
            if value is not None and key in self.settings:
                # Ignore already-masked placeholder if unchanged in UI
                if key == "rtsp_url" and "***@" in str(value):
                    continue
                self.settings[key] = value
        RUNTIME_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RUNTIME_SETTINGS_PATH.write_text(json.dumps(self.settings, indent=2), encoding="utf-8")
        return self.get_settings(masked=True)


config_manager = ConfigManager()
