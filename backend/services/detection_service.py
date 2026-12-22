"""Thread-safe live detection, browser camera, video processing, DB batching, and WS orchestration."""

from __future__ import annotations

import base64
import json
import logging
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from backend.config import config_manager
from backend.database import (
    AlertEvidenceRecord,
    AlertRecord,
    BehavioralTimelineRecord,
    CameraRecord,
    DetectionEventRecord,
    DetectionSession,
    InteractionEventRecord,
    ParkingSessionRecord,
    PerformanceMetricRecord,
    PersonTrackRecord,
    PersonVehicleAssociationRecord,
    RiskAssessmentRecord,
    SessionLocal,
    VehicleTrackRecord,
    VideoJob,
    commit_with_retry,
)
from backend.services.ws_manager import ws_manager
from computer_vision.pipeline import SurveillancePipeline
from computer_vision.types import ActivityState
from computer_vision.video_processor import (
    BrowserCompatibleVideoWriter,
    VideoSource,
    probe_available_webcams,
    sanitize_source_url,
    validate_frame,
)

logger = logging.getLogger(__name__)

# Validated performance profiles (can be changed at runtime without touching code)
PERFORMANCE_PROFILES: dict[str, dict[str, Any]] = {
    "low_end": {
        "active_model": "models/yolo11n.pt",
        "imgsz": 416,
        "spatial_mode": "adaptive_perspective",
        "frame_skip": 2,
        "show_depth_overlay": False,
    },
    "balanced": {
        "active_model": "models/yolo11n.pt",
        "imgsz": 640,
        "spatial_mode": "adaptive_perspective",
        "frame_skip": 1,
    },
    "high_accuracy": {
        "active_model": "models/yolo11s.pt",
        "imgsz": 640,
        "spatial_mode": "depth_verification",
        "frame_skip": 1,
    },
}


def _encode_jpeg_bytes(frame_bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return bytes(buf) if ok else b""


def _encode_jpeg_b64(frame_bgr: np.ndarray, quality: int = 80) -> str:
    raw = _encode_jpeg_bytes(frame_bgr, quality=quality)
    return base64.b64encode(raw).decode("ascii") if raw else ""


def _decode_b64_image(data_uri_or_b64: str) -> np.ndarray | None:
    if not data_uri_or_b64:
        return None
    raw_b64 = data_uri_or_b64.split(",", 1)[-1].strip()
    try:
        arr = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img if validate_frame(img) else None
    except Exception:
        return None


def _sample_system_usage() -> dict[str, Any]:
    cpu_pct = float(psutil.cpu_percent(interval=None))
    mem = psutil.virtual_memory()
    proc_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    gpu_pct: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0)
            total = max(1, torch.cuda.get_device_properties(0).total_memory)
            gpu_pct = round((allocated / total) * 100.0, 2)
    except Exception:
        gpu_pct = None
    return {
        "cpu_percent": round(cpu_pct, 1),
        "ram_mb": round(proc_mb, 1),
        "system_ram_percent": round(float(mem.percent), 1),
        "gpu_percent": gpu_pct,
    }


def _save_alert_to_db(alert_data: dict[str, Any]) -> dict[str, Any]:
    db = SessionLocal()
    try:
        seq = alert_data.get("behavioral_sequence") or alert_data.get("details", {}).get("behavioral_sequence", [])
        rec = AlertRecord(
            alert_uid=alert_data["alert_uid"],
            session_id=alert_data.get("session_id"),
            video_timestamp_sec=float(alert_data.get("video_timestamp_sec", 0.0)),
            camera_id=str(alert_data.get("camera_id", "cam-01")),
            person_track_id=int(alert_data["person_track_id"]),
            vehicle_track_id=int(alert_data["vehicle_track_id"]),
            vehicle_class=alert_data.get("vehicle_class"),
            previous_vehicle_id=alert_data.get("previous_vehicle_id"),
            previous_vehicle_class=alert_data.get("previous_vehicle_class"),
            target_vehicle_id=alert_data.get("target_vehicle_id", alert_data["vehicle_track_id"]),
            target_vehicle_class=alert_data.get("target_vehicle_class", alert_data.get("vehicle_class")),
            risk_score=float(alert_data.get("heuristic_risk_score", 0.0)),
            evidence_reliability=str(alert_data.get("evidence_reliability", "MEDIUM")),
            risk_explanation=str(alert_data.get("risk_explanation", "")),
            behavioral_sequence_json=json.dumps(seq),
            activity_type=str(alert_data["activity_type"]),
            severity=str(alert_data["severity"]),
            state=str(alert_data["state"]),
            duration_sec=float(alert_data["duration_sec"]),
            approach_count=int(alert_data["approach_count"]),
            confidence=float(alert_data["confidence"]),
            spatial_method=str(alert_data["spatial_method"]),
            review_status="PENDING_REVIEW",
            snapshot_path=alert_data.get("snapshot_path"),
            clip_path=alert_data.get("clip_path"),
            details_json=json.dumps(alert_data.get("details", {})),
        )
        db.add(rec)
        if alert_data.get("snapshot_path"):
            db.add(
                AlertEvidenceRecord(
                    alert_uid=alert_data["alert_uid"],
                    evidence_type="snapshot",
                    file_path=str(alert_data["snapshot_path"]),
                    pre_event_sec=0.0,
                    post_event_sec=0.0,
                    duration_sec=0.0,
                    ready=True,
                )
            )
        if alert_data.get("clip_path"):
            pre_s = float(alert_data.get("pre_event_sec", 10.0))
            post_s = float(alert_data.get("post_event_sec", 10.0))
            db.add(
                AlertEvidenceRecord(
                    alert_uid=alert_data["alert_uid"],
                    evidence_type="clip",
                    file_path=str(alert_data["clip_path"]),
                    pre_event_sec=pre_s,
                    post_event_sec=post_s,
                    duration_sec=pre_s + post_s,
                    ready=True,
                )
            )
        commit_with_retry(db)
        db.refresh(rec)
        payload = {
            **alert_data,
            "id": rec.id,
            "behavioral_sequence": seq,
            "snapshot_url": f"/{rec.snapshot_path}" if rec.snapshot_path else None,
            "clip_url": f"/{rec.clip_path}" if rec.clip_path else None,
        }
    except Exception as exc:
        db.rollback()
        logger.error("Failed persisting alert to SQLite: %s", exc)
        payload = {
            **alert_data,
            "snapshot_url": f"/{alert_data['snapshot_path']}" if alert_data.get("snapshot_path") else None,
            "clip_url": f"/{alert_data['clip_path']}" if alert_data.get("clip_path") else None,
        }
    finally:
        db.close()

    ws_manager.broadcast_sync("alerts", {"type": "new_alert", "alert": payload})
    return payload


@dataclass
class _QueuedFrame:
    frame_id: int
    capture_monotonic: float
    video_timestamp_sec: float
    frame: np.ndarray


@dataclass
class LiveStateSnapshot:
    status: str = "OFFLINE"  # OFFLINE|CONNECTING|LIVE|PAUSED|RECONNECTING|ERROR|STOPPED|COMPLETED
    status_message: str = "Camera Offline — No Active Stream"
    running: bool = False
    paused: bool = False
    is_live_data: bool = False
    session_id: str | None = None
    camera_id: str = "cam-01"
    source_type: str | None = None
    source_masked: str | None = None
    spatial_mode: str = "adaptive_perspective"
    show_depth_overlay: bool = False
    show_boxes: bool = True
    show_track_ids: bool = True
    show_association_lines: bool = True
    show_behavior_overlays: bool = True
    pose_enabled: bool = True
    playback_speed: float = 1.0
    frame_skip: int = 1
    performance_profile: str = "balanced"
    active_model: str = "models/yolo11n.pt"
    device: str = "cpu"
    frame_id: int = 0
    frame_width: int = 0
    frame_height: int = 0
    capture_fps: float | None = None
    fps: float | None = None
    display_fps: float | None = None
    inference_ms: float | None = None
    end_to_end_ms: float | None = None
    depth_latency_ms: float = 0.0
    depth_available: bool = False
    depth_fallback_reason: str | None = None
    dropped_frames: int = 0
    reconnect_attempt: int = 0
    person_count: int | None = None
    vehicle_count: int | None = None
    parked_vehicle_count: int | None = None
    moving_vehicle_count: int | None = None
    unique_vehicle_count: int = 0
    unique_person_count: int = 0
    active_proximity_count: int = 0
    class_counts: dict[str, int] = field(
        default_factory=lambda: {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
    )
    detections: list[dict[str, Any]] = field(default_factory=list)
    active_events: list[dict[str, Any]] = field(default_factory=list)
    associations: list[dict[str, Any]] = field(default_factory=list)
    behavioral_events: list[dict[str, Any]] = field(default_factory=list)
    parking_sessions: list[dict[str, Any]] = field(default_factory=list)
    behavioral_summary: dict[str, Any] = field(default_factory=dict)
    pose_status: dict[str, Any] = field(default_factory=dict)
    action_classifier_status: dict[str, Any] = field(default_factory=dict)
    recording_active: bool = False
    recording_path: str | None = None
    started_at_iso: str | None = None
    session_duration_sec: float = 0.0
    last_error: str | None = None


class DetectionService:
    """Manages shared SurveillancePipeline, decoupled capture/inference workers, browser cam & offline jobs."""

    def __init__(self) -> None:
        self._pipeline_lock = threading.Lock()
        self._pipeline: SurveillancePipeline | None = None

        self._worker_lock = threading.RLock()
        self._state = LiveStateSnapshot()
        self._stop_event: threading.Event | None = None
        self._pause_event: threading.Event | None = None
        self._capture_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._frame_queue: queue.Queue[_QueuedFrame] = queue.Queue(maxsize=2)
        self._raw_source_target: str | int | None = None
        self._loop_video: bool = False
        self._latest_frame_bgr: np.ndarray | None = None
        self._latest_payload: dict[str, Any] | None = None

        # Recording & video jobs
        self._rec_lock = threading.Lock()
        self._rec_writer: BrowserCompatibleVideoWriter | None = None
        self._rec_rel_path: str | None = None
        self._job_lock = threading.Lock()
        self._cancelled_jobs: set[str] = set()

        # In-memory track summaries & DB flush accumulators for current session
        self._track_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._active_episode_keys: dict[tuple[int, int], tuple[str, str]] = {}
        self._saved_timeline_steps: set[tuple[str, str]] = set()
        self._saved_risk_keys: dict[str, str] = {}
        self._session_fps_samples: deque[float] = deque(maxlen=120)
        self._session_inf_samples: deque[float] = deque(maxlen=120)
        self._session_alerts_count: int = 0
        self._started_monotonic: float = 0.0
        self._pause_started_monotonic: float | None = None
        self._paused_total_sec: float = 0.0

    # ------------------------------------------------------------------
    # Pipeline Construction & Configuration
    # ------------------------------------------------------------------

    def get_pipeline(self) -> SurveillancePipeline:
        if self._pipeline is None:
            s = config_manager.get_settings(masked=False)
            self._pipeline = SurveillancePipeline(
                model_path=s.get("active_model", "models/yolo11n.pt"),
                use_custom_if_available=bool(s.get("use_custom_if_available", False)),
                device=s.get("device", "auto"),
                confidence_threshold=float(s.get("confidence_threshold", 0.40)),
                iou_threshold=float(s.get("iou_threshold", 0.50)),
                imgsz=int(s.get("imgsz", 640)),
                tracking_enabled=bool(s.get("tracking_enabled", True)),
                spatial_mode=s.get("spatial_mode", "adaptive_perspective"),
                fixed_distance_px=float(s.get("fixed_distance_px", 120.0)),
                adaptive_distance_ratio=float(s.get("adaptive_distance_ratio", 0.95)),
                depth_model_id=s.get("depth_model_id", "Intel/dpt-large"),
                depth_interval_frames=int(s.get("depth_interval_frames", 5)),
                depth_diff_threshold=float(s.get("depth_diff_threshold", 0.18)),
                proximity_warning_sec=float(s.get("proximity_warning_sec", 3.0)),
                loitering_warning_sec=float(s.get("loitering_warning_sec", 10.0)),
                extended_interaction_sec=float(s.get("extended_interaction_sec", 20.0)),
                alert_cooldown_sec=float(s.get("alert_cooldown_sec", 30.0)),
                parked_window_sec=float(s.get("parked_window_sec", 5.0)),
                parking_confirmation_sec=float(s.get("parking_confirmation_sec", 5.0)),
                person_separation_sec=float(s.get("person_separation_sec", 2.0)),
                other_vehicle_proximity_sec=float(s.get("other_vehicle_proximity_sec", 3.0)),
                continuous_interaction_sec=float(s.get("continuous_interaction_sec", 5.0)),
                repeated_interaction_window_sec=float(s.get("repeated_interaction_window_sec", 15.0)),
                pose_enabled=bool(s.get("pose_enabled", True)),
                pose_model_path=str(s.get("pose_model", "models/yolo11n-pose.pt")),
                pose_min_confidence=float(s.get("pose_min_confidence", 0.35)),
                pre_event_sec=float(s.get("pre_event_sec", 10.0)),
                post_event_sec=float(s.get("post_event_sec", 10.0)),
                post_event_frames=max(0, int(float(s.get("post_event_sec", 10.0)) * 15)),
                evidence_dir=str(config_manager.evidence_dir),
                on_alert_callback=self._on_alert_generated,
            )
        return self._pipeline

    def _on_alert_generated(self, alert_data: dict[str, Any]) -> None:
        self._session_alerts_count += 1
        _save_alert_to_db(alert_data)

    def apply_settings(self, settings: dict[str, Any]) -> None:
        with self._pipeline_lock:
            pipeline = self.get_pipeline()
            pipeline.configure(**settings)
            if "save_snapshots" in settings:
                pipeline.alert_manager.save_snapshots = bool(settings["save_snapshots"])
            if "save_clips" in settings:
                pipeline.alert_manager.save_clips = bool(settings["save_clips"])
            if "post_event_sec" in settings and settings["post_event_sec"] is not None:
                pipeline.alert_manager.post_event_frames = max(
                    0, int(float(settings["post_event_sec"]) * pipeline.alert_manager.clip_fps)
                )
            desired_model = settings.get("active_model")
            if desired_model:
                model_path = Path(desired_model)
                if not model_path.is_absolute():
                    model_path = config_manager.root_dir / model_path
                if str(pipeline.detector.model_path) != str(model_path):
                    pipeline.detector.load_model(model_path)

            info = pipeline.detector.model_info()
            self._state.active_model = info["model_name"]
            self._state.device = info["device"]
            if "spatial_mode" in settings and settings["spatial_mode"]:
                self._state.spatial_mode = str(settings["spatial_mode"])
            if "performance_profile" in settings and settings["performance_profile"]:
                self._state.performance_profile = str(settings["performance_profile"])
            if "frame_skip" in settings and settings["frame_skip"] is not None:
                self._state.frame_skip = max(1, int(settings["frame_skip"]))
            if "show_boxes" in settings and settings["show_boxes"] is not None:
                self._state.show_boxes = bool(settings["show_boxes"])
            if "show_track_ids" in settings and settings["show_track_ids"] is not None:
                self._state.show_track_ids = bool(settings["show_track_ids"])
            if "show_association_lines" in settings and settings["show_association_lines"] is not None:
                self._state.show_association_lines = bool(settings["show_association_lines"])
            if "show_behavior_overlays" in settings and settings["show_behavior_overlays"] is not None:
                self._state.show_behavior_overlays = bool(settings["show_behavior_overlays"])
            if "pose_enabled" in settings and settings["pose_enabled"] is not None:
                self._state.pose_enabled = bool(settings["pose_enabled"])

    def apply_performance_profile(self, profile: str) -> dict[str, Any]:
        key = str(profile or "balanced").strip().lower()
        preset = dict(PERFORMANCE_PROFILES.get(key, PERFORMANCE_PROFILES["balanced"]))
        if key == "high_accuracy" and config_manager.get_settings().get("use_custom_if_available"):
            custom_p = config_manager.root_dir / "models" / "best.pt"
            if custom_p.exists() and custom_p.stat().st_size > 100_000:
                preset["active_model"] = "models/best.pt"
        preset["performance_profile"] = key
        updated = config_manager.update_settings(preset)
        self.apply_settings(updated)
        return updated

    def reload_model(self, model_path: str) -> None:
        resolved = Path(model_path)
        if not resolved.is_absolute():
            resolved = config_manager.root_dir / model_path
        with self._pipeline_lock:
            pipeline = self.get_pipeline()
            pipeline.detector.load_model(resolved)
            info = pipeline.detector.model_info()
            self._state.active_model = info["model_name"]
            self._state.device = info["device"]

    # ------------------------------------------------------------------
    # Camera Discovery & Source Resolution (Credential-Safe)
    # ------------------------------------------------------------------

    def discover_cameras(self) -> list[dict[str, Any]]:
        webcams = probe_available_webcams(max_index=4)
        cameras: list[dict[str, Any]] = []
        for cam in webcams:
            cameras.append(
                {
                    "camera_id": f"webcam-{cam['index']}",
                    "name": cam["name"],
                    "source_type": "webcam",
                    "source_target": str(cam["index"]),
                    "available": True,
                    "backend": cam["backend"],
                    "resolution": f"{cam['width']}x{cam['height']}",
                }
            )
        cameras.append(
            {
                "camera_id": "browser-cam",
                "name": "Browser Camera (WebRTC / getUserMedia)",
                "source_type": "browser_webcam",
                "source_target": "browser",
                "available": True,
                "backend": "browser",
                "resolution": "client",
            }
        )
        demo_dir = config_manager.datasets_dir / "demo"
        if demo_dir.exists():
            for fp in sorted(demo_dir.glob("*.mp4")):
                cameras.append(
                    {
                        "camera_id": f"demo-{fp.stem}",
                        "name": f"Demo Sample: {fp.name}",
                        "source_type": "demo",
                        "source_target": str(fp.relative_to(config_manager.root_dir)).replace("\\", "/"),
                        "available": True,
                        "backend": "mp4",
                        "resolution": "recorded",
                    }
                )
        return cameras

    def _resolve_raw_source(self, source_type: str, source_path: str | None) -> str | int:
        st = source_type.lower().strip()
        if st == "webcam":
            val = (source_path or "0").strip()
            return int(val) if val.isdigit() else val
        if st == "browser_webcam":
            return "browser"
        if st == "demo":
            if source_path and Path(source_path).exists():
                return source_path
            demo_dir = config_manager.datasets_dir / "demo"
            mp4s = sorted(demo_dir.glob("*.mp4"))
            if not mp4s:
                raise FileNotFoundError("No sample demo video found in datasets/demo/.")
            preferred = [p for p in mp4s if "parking" in p.name.lower()]
            return str(preferred[0] if preferred else mp4s[0])
        if st in ("local", "uploaded"):
            if not source_path:
                raise ValueError("A valid video file path must be provided.")
            p = Path(source_path)
            if not p.is_absolute():
                p = config_manager.root_dir / p
            if not p.exists():
                raise FileNotFoundError(f"Video file not found: {p}")
            return str(p)
        if st == "rtsp":
            url = (source_path or config_manager.get_raw_rtsp_url() or "").strip()
            if not url or "***@" in url:
                url = config_manager.get_raw_rtsp_url().strip()
            if not url or not url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
                raise ValueError("Please provide a valid authorized RTSP or HTTP stream URL.")
            return url
        raise ValueError(f"Unsupported source_type: {source_type}")

    # ------------------------------------------------------------------
    # Worker Lifecycle (Start, Stop, Pause, Resume, Restart)
    # ------------------------------------------------------------------

    def _clear_frame_queue(self) -> None:
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _stop_workers_locked(self, final_status: str = "STOPPED", status_msg: str | None = None) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._pause_event is not None:
            self._pause_event.clear()

        threads = [t for t in (self._capture_thread, self._inference_thread) if t is not None]
        self._clear_frame_queue()
        for t in threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=4.0)

        self._capture_thread = None
        self._inference_thread = None
        self._clear_frame_queue()

        self.stop_recording()
        try:
            with self._pipeline_lock:
                if self._pipeline is not None:
                    self._pipeline.alert_manager.flush_pending_clips()
        except Exception:
            pass

        prev_session = self._state.session_id
        prev_camera = self._state.camera_id
        if prev_session:
            self._flush_session_to_db(
                session_id=prev_session,
                camera_id=prev_camera,
                final_status=final_status,
                force_tracks=True,
                force_perf=False,
            )

        self._state.running = False
        self._state.paused = False
        self._state.is_live_data = False
        self._state.status = final_status
        self._state.status_message = status_msg or (
            "Stream Completed"
            if final_status == "COMPLETED"
            else "Stream Error"
            if final_status == "ERROR"
            else "Camera Offline — Stream Stopped"
        )
        self._state.fps = None
        self._state.capture_fps = None
        self._state.display_fps = None
        self._state.inference_ms = None
        self._state.end_to_end_ms = None
        self._state.vehicle_count = None
        self._state.person_count = None
        self._state.parked_vehicle_count = None
        self._state.moving_vehicle_count = None
        self._state.unique_vehicle_count = 0
        self._state.unique_person_count = 0
        self._state.active_proximity_count = 0
        self._state.class_counts = {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
        self._state.detections = []
        self._state.active_events = []
        self._state.associations = []
        self._state.behavioral_events = []
        self._state.parking_sessions = []
        self._state.behavioral_summary = {}
        self._latest_frame_bgr = None
        self._latest_payload = None
        self._broadcast_state_sync()

    def start_live(
        self,
        source_type: str,
        source_path: str | None,
        camera_id: str,
        spatial_mode: str | None = None,
        show_depth_overlay: bool = False,
        playback_speed: float = 1.0,
        performance_profile: str | None = None,
        model_name: str | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        imgsz: int | None = None,
        tracking_enabled: bool | None = None,
        loop_video: bool = False,
        show_boxes: bool = True,
        show_track_ids: bool = True,
        show_association_lines: bool = True,
        show_behavior_overlays: bool = True,
        pose_enabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._worker_lock:
            self._stop_workers_locked(final_status="STOPPED")

            if performance_profile:
                self.apply_performance_profile(performance_profile)

            raw_target = self._resolve_raw_source(source_type, source_path)
            masked_target = sanitize_source_url(raw_target)
            cfg = config_manager.get_settings()

            patch: dict[str, Any] = {}
            if spatial_mode:
                patch["spatial_mode"] = spatial_mode
            if model_name:
                patch["active_model"] = f"models/{model_name}" if not str(model_name).startswith("models/") else model_name
            if confidence_threshold is not None:
                patch["confidence_threshold"] = confidence_threshold
            if iou_threshold is not None:
                patch["iou_threshold"] = iou_threshold
            if imgsz is not None:
                patch["imgsz"] = imgsz
            if tracking_enabled is not None:
                patch["tracking_enabled"] = tracking_enabled
            if pose_enabled is not None:
                patch["pose_enabled"] = pose_enabled
            if patch:
                cfg = config_manager.update_settings(patch)
                self.apply_settings(cfg)

            # Validate openability synchronously for local webcam / file BEFORE entering async workers
            # so bad webcam index / missing video surfaces an immediate clear 400 error if unreachable.
            is_webcam_or_file = source_type in ("webcam", "demo", "local", "uploaded")
            if is_webcam_or_file:
                probe = VideoSource(raw_target)
                opened = probe.open()
                probe.release()
                if not opened:
                    err_msg = (
                        f"Unable to open {source_type} source ({masked_target}). "
                        "Check camera connection/permissions or choose Browser Webcam / Video file."
                    )
                    self._state.status = "ERROR"
                    self._state.status_message = err_msg
                    self._state.last_error = err_msg
                    raise RuntimeError(err_msg)

            with self._pipeline_lock:
                pipeline = self.get_pipeline()
                pipeline.reset_state()
                info = pipeline.detector.model_info()

            session_id = f"sess_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self._raw_source_target = raw_target
            self._loop_video = bool(loop_video)
            self._track_cache.clear()
            self._active_episode_keys.clear()
            self._saved_timeline_steps.clear()
            self._saved_risk_keys.clear()
            self._session_fps_samples.clear()
            self._session_inf_samples.clear()
            self._session_alerts_count = 0
            self._started_monotonic = time.monotonic()
            self._pause_started_monotonic = None
            self._paused_total_sec = 0.0

            stop_evt = threading.Event()
            pause_evt = threading.Event()
            self._stop_event = stop_evt
            self._pause_event = pause_evt

            self._state = LiveStateSnapshot(
                status="CONNECTING",
                status_message=f"Connecting to {source_type} ({masked_target})...",
                running=True,
                paused=False,
                is_live_data=False,
                session_id=session_id,
                camera_id=camera_id,
                source_type=source_type,
                source_masked=masked_target,
                spatial_mode=str(cfg.get("spatial_mode", "adaptive_perspective")),
                show_depth_overlay=bool(show_depth_overlay),
                show_boxes=bool(show_boxes),
                show_track_ids=bool(show_track_ids),
                show_association_lines=bool(show_association_lines),
                show_behavior_overlays=bool(show_behavior_overlays),
                pose_enabled=bool(cfg.get("pose_enabled", True) if pose_enabled is None else pose_enabled),
                playback_speed=max(0.25, min(4.0, float(playback_speed))),
                frame_skip=max(1, int(cfg.get("frame_skip", 1))),
                performance_profile=str(cfg.get("performance_profile", "balanced")),
                active_model=info["model_name"],
                device=info["device"],
                started_at_iso=datetime.now(timezone.utc).isoformat(),
            )

            self._create_session_in_db(session_id, camera_id, source_type, masked_target, info)

            self._inference_thread = threading.Thread(
                target=self._inference_worker_loop,
                args=(session_id, stop_evt, pause_evt),
                daemon=True,
                name=f"vg-infer-{session_id[-6:]}",
            )
            self._inference_thread.start()

            if source_type != "browser_webcam":
                self._capture_thread = threading.Thread(
                    target=self._capture_worker_loop,
                    args=(session_id, raw_target, source_type, stop_evt, pause_evt),
                    daemon=True,
                    name=f"vg-cap-{session_id[-6:]}",
                )
                self._capture_thread.start()
            else:
                self._state.status = "CONNECTING"
                self._state.status_message = "Waiting for browser webcam frames (getUserMedia)..."

            self._broadcast_state_sync()
            return self.get_status()

    def stop_live(self) -> dict[str, Any]:
        with self._worker_lock:
            self._stop_workers_locked(
                final_status="STOPPED", status_msg="Camera Offline — Detection Stopped"
            )
            return self.get_status()

    def pause_live(self) -> dict[str, Any]:
        with self._worker_lock:
            if self._state.running and self._pause_event and not self._state.paused:
                self._pause_event.set()
                self._pause_started_monotonic = time.monotonic()
                self._state.paused = True
                self._state.status = "PAUSED"
                self._state.status_message = "Detection Paused"
                self._broadcast_state_sync()
            return self.get_status()

    def resume_live(self) -> dict[str, Any]:
        with self._worker_lock:
            if self._state.running and self._pause_event and self._state.paused:
                self._pause_event.clear()
                if self._pause_started_monotonic is not None:
                    self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_monotonic)
                    self._pause_started_monotonic = None
                self._state.paused = False
                self._state.status = "LIVE"
                self._state.status_message = "Live Detection Active"
                self._broadcast_state_sync()
            return self.get_status()

    def restart_live(self) -> dict[str, Any]:
        with self._worker_lock:
            if not self._state.source_type:
                raise ValueError("No active or prior camera session to restart.")
            source_type = self._state.source_type
            raw_target = self._raw_source_target
            camera_id = self._state.camera_id
            mode = self._state.spatial_mode
            depth_ov = self._state.show_depth_overlay
            speed = self._state.playback_speed
            boxes = self._state.show_boxes
            ids = self._state.show_track_ids
            assoc_lines = self._state.show_association_lines
            beh_ov = self._state.show_behavior_overlays
            pose_en = self._state.pose_enabled
            loop_vid = self._loop_video
            return self.start_live(
                source_type=source_type,
                source_path=str(raw_target) if raw_target is not None else None,
                camera_id=camera_id,
                spatial_mode=mode,
                show_depth_overlay=depth_ov,
                playback_speed=speed,
                loop_video=loop_vid,
                show_boxes=boxes,
                show_track_ids=ids,
                show_association_lines=assoc_lines,
                show_behavior_overlays=beh_ov,
                pose_enabled=pose_en,
            )

    def control_live(
        self,
        action: str,
        playback_speed: float | None = None,
        spatial_mode: str | None = None,
        show_depth_overlay: bool | None = None,
        show_boxes: bool | None = None,
        show_track_ids: bool | None = None,
        show_association_lines: bool | None = None,
        show_behavior_overlays: bool | None = None,
        pose_enabled: bool | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        imgsz: int | None = None,
        tracking_enabled: bool | None = None,
        active_model: str | None = None,
        performance_profile: str | None = None,
        frame_skip: int | None = None,
    ) -> dict[str, Any]:
        act = action.lower().strip()
        if act in ("play", "resume"):
            return self.resume_live()
        if act == "pause":
            return self.pause_live()
        if act == "restart":
            return self.restart_live()

        patch: dict[str, Any] = {}
        if act == "set_profile" and performance_profile:
            self.apply_performance_profile(performance_profile)
            return self.get_status()

        if act == "set_speed" and playback_speed is not None:
            self._state.playback_speed = max(0.25, min(4.0, float(playback_speed)))
        if act == "set_mode" and spatial_mode:
            patch["spatial_mode"] = spatial_mode
        if act == "toggle_depth" and show_depth_overlay is not None:
            self._state.show_depth_overlay = bool(show_depth_overlay)
        if act == "toggle_boxes" and show_boxes is not None:
            self._state.show_boxes = bool(show_boxes)
        if act == "toggle_track_ids" and show_track_ids is not None:
            self._state.show_track_ids = bool(show_track_ids)
        if act == "toggle_association_lines" and show_association_lines is not None:
            self._state.show_association_lines = bool(show_association_lines)
        if act == "toggle_behavior_overlays" and show_behavior_overlays is not None:
            self._state.show_behavior_overlays = bool(show_behavior_overlays)
        if act == "toggle_pose" and pose_enabled is not None:
            self._state.pose_enabled = bool(pose_enabled)
            patch["pose_enabled"] = bool(pose_enabled)

        for k, val in (
            ("confidence_threshold", confidence_threshold),
            ("iou_threshold", iou_threshold),
            ("imgsz", imgsz),
            ("tracking_enabled", tracking_enabled),
            ("active_model", active_model),
            ("frame_skip", frame_skip),
        ):
            if val is not None:
                patch[k] = val

        if patch:
            updated = config_manager.update_settings(patch)
            self.apply_settings(updated)
        return self.get_status()

    # ------------------------------------------------------------------
    # Browser getUserMedia Frame Ingestion
    # ------------------------------------------------------------------

    def ingest_browser_frame(
        self,
        frame_b64: str,
        camera_id: str | None = None,
        session_id: str | None = None,
        timestamp_ms: float | None = None,
    ) -> dict[str, Any]:
        with self._worker_lock:
            if not self._state.running or self._state.source_type != "browser_webcam":
                raise RuntimeError("Browser webcam detection session is not running.")
            if session_id and self._state.session_id and session_id != self._state.session_id:
                raise RuntimeError("Stale browser session ID.")
            if self._state.paused:
                return {"accepted": False, "reason": "paused", "frame_id": self._state.frame_id}

        img = _decode_b64_image(frame_b64)
        if img is None:
            return {"accepted": False, "reason": "invalid_frame"}

        now_mono = time.monotonic()
        elapsed = max(0.0, now_mono - self._started_monotonic - self._paused_total_sec)
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
                self._state.dropped_frames += 1
            except queue.Empty:
                pass

        next_id = self._state.frame_id + 1
        try:
            self._frame_queue.put_nowait(
                _QueuedFrame(
                    frame_id=next_id,
                    capture_monotonic=now_mono,
                    video_timestamp_sec=elapsed,
                    frame=img,
                )
            )
            return {"accepted": True, "frame_id": next_id}
        except queue.Full:
            self._state.dropped_frames += 1
            return {"accepted": False, "reason": "queue_full"}

    # ------------------------------------------------------------------
    # Decoupled Capture Worker & Inference Worker
    # ------------------------------------------------------------------

    def _capture_worker_loop(
        self,
        session_id: str,
        raw_target: str | int,
        source_type: str,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        is_live_stream = source_type in ("webcam", "rtsp")
        max_attempts = max(1, int(config_manager.get_settings().get("reconnect_max_attempts", 5)))
        backoff_base = max(0.5, float(config_manager.get_settings().get("reconnect_backoff_sec", 2.0)))

        vs = VideoSource(raw_target)
        cap_idx = 0
        cap_fps_ema = 0.0
        last_cap_t = time.perf_counter()
        reconnect_attempts = 0
        consecutive_bad = 0

        try:
            while not stop_event.is_set():
                if not vs.open():
                    if is_live_stream and reconnect_attempts < max_attempts:
                        reconnect_attempts += 1
                        wait_sec = min(30.0, backoff_base * (2 ** (reconnect_attempts - 1)))
                        self._state.status = "RECONNECTING"
                        self._state.reconnect_attempt = reconnect_attempts
                        self._state.status_message = (
                            f"Reconnecting to {source_type} (attempt {reconnect_attempts}/{max_attempts})..."
                        )
                        self._broadcast_state_sync()
                        stop_event.wait(wait_sec)
                        continue
                    err = f"Disconnected from {source_type} ({sanitize_source_url(raw_target)})."
                    self._state.last_error = err
                    self._finish_worker_from_capture(session_id, "ERROR", err)
                    return

                reconnect_attempts = 0
                consecutive_bad = 0
                source_fps = max(1.0, vs.fps)
                self._state.status = "PAUSED" if pause_event.is_set() else "LIVE"
                self._state.reconnect_attempt = 0
                self._state.status_message = "Stream Connected — Running YOLO11 Inference"
                self._broadcast_state_sync()

                while not stop_event.is_set():
                    if pause_event.is_set():
                        stop_event.wait(0.05)
                        last_cap_t = time.perf_counter()
                        continue

                    ok, frame = vs.read_frame()
                    if not ok or frame is None:
                        if is_live_stream:
                            consecutive_bad += 1
                            if consecutive_bad < 5:
                                stop_event.wait(0.05)
                                continue
                            logger.warning("Live stream %s lost signal; initiating reconnect.", sanitize_source_url(raw_target))
                            vs.release()
                            break
                        else:
                            if self._loop_video and vs.cap is not None:
                                vs.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                continue
                            self._finish_worker_from_capture(session_id, "COMPLETED", "Recorded video analysis completed.")
                            return

                    consecutive_bad = 0
                    cap_idx += 1
                    now_mono = time.monotonic()
                    now_perf = time.perf_counter()
                    dt_cap = max(1e-3, now_perf - last_cap_t)
                    last_cap_t = now_perf
                    inst_cap_fps = 1.0 / dt_cap
                    cap_fps_ema = inst_cap_fps if cap_fps_ema == 0.0 else (0.85 * cap_fps_ema + 0.15 * inst_cap_fps)
                    self._state.capture_fps = round(cap_fps_ema, 2)

                    frame_skip = max(1, self._state.frame_skip)
                    if is_live_stream and frame_skip > 1 and (cap_idx % frame_skip) != 1:
                        continue

                    video_ts = (
                        max(0.0, now_mono - self._started_monotonic - self._paused_total_sec)
                        if is_live_stream
                        else (cap_idx / source_fps)
                    )

                    item = _QueuedFrame(
                        frame_id=cap_idx,
                        capture_monotonic=now_mono,
                        video_timestamp_sec=video_ts,
                        frame=frame,
                    )

                    if is_live_stream:
                        # Latest frame wins: bound latency strictly
                        if self._frame_queue.full():
                            try:
                                self._frame_queue.get_nowait()
                                self._state.dropped_frames += 1
                            except queue.Empty:
                                pass
                        try:
                            self._frame_queue.put_nowait(item)
                        except queue.Full:
                            self._state.dropped_frames += 1
                    else:
                        while not stop_event.is_set():
                            try:
                                self._frame_queue.put(item, timeout=0.25)
                                break
                            except queue.Full:
                                continue
                        # Respect requested playback speed for recorded preview streams
                        target_delay = 1.0 / max(1.0, source_fps * self._state.playback_speed)
                        time.sleep(min(0.12, max(0.005, target_delay * 0.5)))

        except Exception as exc:
            logger.exception("Capture worker failed for session %s: %s", session_id, exc)
            self._state.last_error = str(exc)
            self._finish_worker_from_capture(session_id, "ERROR", str(exc))
        finally:
            vs.release()

    def _finish_worker_from_capture(self, session_id: str, final_status: str, message: str) -> None:
        # Drain remaining queued frames briefly if COMPLETED before closing inference
        if final_status == "COMPLETED":
            deadline = time.monotonic() + 2.0
            while not self._frame_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.05)

        if self._state.session_id != session_id:
            return
        if self._stop_event:
            self._stop_event.set()
        if self._pipeline is not None:
            try:
                self._pipeline.alert_manager.flush_pending_clips()
            except Exception:
                pass
        self._flush_session_to_db(
            session_id=session_id,
            camera_id=self._state.camera_id,
            final_status=final_status,
            force_tracks=True,
            force_perf=False,
        )
        self._state.running = False
        self._state.paused = False
        self._state.is_live_data = False
        self._state.status = final_status
        self._state.status_message = message
        self._broadcast_state_sync()

    def _inference_worker_loop(
        self,
        session_id: str,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        last_db_flush = time.monotonic()
        last_stats_push = time.monotonic()
        display_fps_ema = 0.0
        last_disp_t = time.perf_counter()

        while not stop_event.is_set():
            if pause_event.is_set():
                stop_event.wait(0.05)
                continue

            try:
                qframe = self._frame_queue.get(timeout=0.2)
            except queue.Empty:
                # Emit periodic heartbeat stats if connecting/reconnecting
                now_m = time.monotonic()
                if (now_m - last_stats_push) >= 1.0:
                    last_stats_push = now_m
                    self._broadcast_state_sync()
                continue

            try:
                with self._pipeline_lock:
                    pipeline = self.get_pipeline()
                    res = pipeline.process_frame(
                        frame=qframe.frame,
                        frame_index=qframe.frame_id,
                        timestamp_sec=qframe.video_timestamp_sec,
                        camera_id=self._state.camera_id,
                        session_id=session_id,
                        mode_override=self._state.spatial_mode,
                        show_depth_overlay=self._state.show_depth_overlay,
                        show_boxes=self._state.show_boxes,
                        show_track_ids=self._state.show_track_ids,
                        show_association_lines=self._state.show_association_lines,
                        show_behavior_overlays=self._state.show_behavior_overlays,
                        render_overlay=True,
                        emit_alerts=True,
                    )
            except Exception as exc:
                logger.exception("Inference error on frame %d: %s", qframe.frame_id, exc)
                self._state.last_error = f"Inference error: {exc}"
                continue

            end_to_end_ms = (time.monotonic() - qframe.capture_monotonic) * 1000.0
            now_perf = time.perf_counter()
            dt_disp = max(1e-3, now_perf - last_disp_t)
            last_disp_t = now_perf
            inst_disp = 1.0 / dt_disp
            display_fps_ema = inst_disp if display_fps_ema == 0.0 else (0.85 * display_fps_ema + 0.15 * inst_disp)

            out_img = res.annotated_frame if res.annotated_frame is not None else qframe.frame
            self._latest_frame_bgr = out_img

            with self._rec_lock:
                if self._rec_writer is not None:
                    try:
                        self._rec_writer.write(out_img)
                    except Exception:
                        pass

            # Build normalized detection list matching Phase 7 JSON contract
            states_by_id: dict[int, ActivityState] = {}
            for act in res.activities:
                cur_p = states_by_id.get(act.person_id, ActivityState.NORMAL)
                cur_v = states_by_id.get(act.vehicle_id, ActivityState.NORMAL)
                states_by_id[act.person_id] = act.state if act.state != ActivityState.NORMAL else cur_p
                states_by_id[act.vehicle_id] = act.state if act.state != ActivityState.NORMAL else cur_v

            detections_list: list[dict[str, Any]] = []
            for trk in res.tracks:
                ev_state = states_by_id.get(trk.track_id, ActivityState.NORMAL).value
                move_status = (
                    trk.movement_status
                    if trk.is_vehicle
                    else ("stationary" if trk.speed_px_per_sec < 8.0 else "moving")
                )
                det_item = {
                    "track_id": trk.track_id,
                    "label_tag": trk.label_tag,
                    "class_name": trk.class_name,
                    "is_vehicle": trk.is_vehicle,
                    "is_person": trk.is_person,
                    "confidence": round(trk.confidence, 3),
                    "bbox": [round(float(c), 1) for c in trk.bbox],
                    "movement": move_status,
                    "is_parked": trk.is_parked,
                    "first_seen_ts": round(trk.first_seen_ts, 2),
                    "visible_duration_sec": round(trk.visible_duration_sec, 1),
                    "event_state": ev_state,
                }
                detections_list.append(det_item)
                # Update in-memory track summary cache for batched DB writes
                kind = "vehicle" if trk.is_vehicle else "person"
                self._track_cache[(kind, trk.track_id)] = det_item

            elevated = [
                a.to_dict()
                for a in res.activities
                if a.state not in (ActivityState.NORMAL, ActivityState.RESOLVED)
            ]

            self._session_fps_samples.append(res.fps)
            self._session_inf_samples.append(res.inference_ms)
            sess_dur = max(0.0, time.monotonic() - self._started_monotonic - self._paused_total_sec)

            # Update shared snapshot state
            self._state.status = "PAUSED" if pause_event.is_set() else "LIVE"
            self._state.status_message = "Live Detection Active"
            self._state.is_live_data = True
            self._state.frame_id = qframe.frame_id
            self._state.frame_width = res.frame_width
            self._state.frame_height = res.frame_height
            self._state.fps = res.fps
            self._state.display_fps = round(display_fps_ema, 2)
            self._state.inference_ms = res.inference_ms
            self._state.end_to_end_ms = round(end_to_end_ms, 2)
            self._state.depth_latency_ms = res.depth_latency_ms
            self._state.depth_available = res.depth_available
            self._state.depth_fallback_reason = res.depth_fallback_reason
            self._state.person_count = res.person_count
            self._state.vehicle_count = res.vehicle_count
            self._state.parked_vehicle_count = res.parked_vehicle_count
            self._state.moving_vehicle_count = res.moving_vehicle_count
            self._state.unique_vehicle_count = res.unique_vehicle_count
            self._state.unique_person_count = res.unique_person_count
            self._state.active_proximity_count = len(elevated)
            self._state.class_counts = dict(res.class_counts)
            self._state.detections = detections_list
            self._state.active_events = elevated
            self._state.associations = list(res.associations)
            self._state.behavioral_events = list(res.behavioral_events)
            self._state.parking_sessions = list(res.parking_sessions)
            self._state.behavioral_summary = dict(res.behavioral_summary)
            self._state.pose_status = dict(res.pose_status)
            self._state.action_classifier_status = dict(res.action_classifier_status)
            self._state.session_duration_sec = round(sess_dur, 1)

            ts_iso = datetime.now(timezone.utc).isoformat()
            detection_meta = {
                "type": "detection_update",
                "session_id": session_id,
                "camera_id": self._state.camera_id,
                "frame_id": qframe.frame_id,
                "timestamp": ts_iso,
                "status": self._state.status,
                "is_live_data": True,
                "fps": res.fps,
                "capture_fps": self._state.capture_fps,
                "display_fps": self._state.display_fps,
                "inference_ms": res.inference_ms,
                "end_to_end_ms": self._state.end_to_end_ms,
                "depth_latency_ms": res.depth_latency_ms,
                "depth_available": res.depth_available,
                "depth_fallback_reason": res.depth_fallback_reason,
                "frame_width": res.frame_width,
                "frame_height": res.frame_height,
                "spatial_mode": self._state.spatial_mode,
                "active_model": self._state.active_model,
                "device": self._state.device,
                "vehicle_count": res.vehicle_count,
                "person_count": res.person_count,
                "parked_vehicle_count": res.parked_vehicle_count,
                "moving_vehicle_count": res.moving_vehicle_count,
                "unique_vehicle_count": res.unique_vehicle_count,
                "unique_person_count": res.unique_person_count,
                "active_proximity_count": len(elevated),
                "dropped_frames": self._state.dropped_frames,
                "session_duration_sec": self._state.session_duration_sec,
                "class_counts": dict(res.class_counts),
                "detections": detections_list,
                "active_events": elevated,
                "new_alerts": res.alerts_generated,
                "activities": [a.to_dict() for a in res.activities if a.state != ActivityState.NORMAL],
                "behavioral_summary": dict(res.behavioral_summary),
                "associations": list(res.associations),
                "behavioral_events": list(res.behavioral_events),
                "parking_sessions": list(res.parking_sessions),
                "pose_status": dict(res.pose_status),
                "action_classifier_status": dict(res.action_classifier_status),
            }
            self._latest_payload = detection_meta

            # Broadcast compressed frame (binary + compatible JSON fallback) & JSON detections
            jpeg_bytes = _encode_jpeg_bytes(out_img, quality=78)
            json_video_fallback = (
                {
                    **detection_meta,
                    "type": "frame",
                    "frame_b64": base64.b64encode(jpeg_bytes).decode("ascii") if jpeg_bytes else "",
                }
                if jpeg_bytes
                else None
            )
            if jpeg_bytes:
                ws_manager.broadcast_video_sync(
                    frame_id=qframe.frame_id,
                    jpeg_bytes=jpeg_bytes,
                    json_fallback=json_video_fallback,
                )
            ws_manager.broadcast_sync("detections", detection_meta)

            # Persist track/event/perf summaries to SQLite in batches (~2.5s) without blocking frame loop
            now_m = time.monotonic()
            if (now_m - last_stats_push) >= 1.0:
                last_stats_push = now_m
                self._broadcast_state_sync()

            self._track_episode_events(session_id, res.activities)
            if (now_m - last_db_flush) >= 2.5:
                last_db_flush = now_m
                self._flush_session_to_db(
                    session_id=session_id,
                    camera_id=self._state.camera_id,
                    final_status=self._state.status,
                    force_tracks=True,
                    force_perf=True,
                )

    # ------------------------------------------------------------------
    # Manual Snapshot & Recording Controls
    # ------------------------------------------------------------------

    def save_manual_snapshot(self) -> dict[str, Any]:
        frame = self._latest_frame_bgr
        if frame is None:
            raise RuntimeError("No active video frame available to capture a snapshot.")
        snap_dir = config_manager.evidence_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        name = f"manual_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}.jpg"
        out = snap_dir / name
        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rel = f"evidence/snapshots/{name}"
        return {"snapshot_path": rel, "snapshot_url": f"/{rel}"}

    def start_recording(self) -> dict[str, Any]:
        with self._rec_lock:
            if self._rec_writer is not None:
                return {"recording": True, "recording_url": f"/{self._rec_rel_path}"}
            frame = self._latest_frame_bgr
            if frame is None:
                raise RuntimeError("Start live detection first before recording.")
            h, w = frame.shape[:2]
            rec_dir = config_manager.evidence_dir / "recordings"
            rec_dir.mkdir(parents=True, exist_ok=True)
            name = f"rec_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}.mp4"
            out = rec_dir / name
            self._rec_writer = BrowserCompatibleVideoWriter(out, width=w, height=h, fps=15.0)
            self._rec_rel_path = f"evidence/recordings/{name}"
            self._state.recording_active = True
            self._state.recording_path = self._rec_rel_path
            return {"recording": True, "recording_url": f"/{self._rec_rel_path}"}

    def stop_recording(self) -> dict[str, Any]:
        with self._rec_lock:
            rel = self._rec_rel_path
            if self._rec_writer is not None:
                try:
                    self._rec_writer.close()
                except Exception:
                    pass
                self._rec_writer = None
            self._rec_rel_path = None
            self._state.recording_active = False
            self._state.recording_path = None
            return {"recording": False, "recording_url": f"/{rel}" if rel else None}

    # ------------------------------------------------------------------
    # DB Session, Track, Event & Telemetry Persistence
    # ------------------------------------------------------------------

    def _create_session_in_db(
        self,
        session_id: str,
        camera_id: str,
        source_type: str,
        masked_target: str,
        model_info: dict[str, Any],
    ) -> None:
        db = SessionLocal()
        try:
            cam = db.query(CameraRecord).filter(CameraRecord.camera_id == camera_id).first()
            if cam is None:
                cam = CameraRecord(
                    camera_id=camera_id,
                    name=f"{camera_id} ({source_type})",
                    source_type=source_type,
                    source_target_masked=masked_target,
                    status="CONNECTING",
                    last_seen_at=datetime.now(timezone.utc),
                )
                db.add(cam)
            else:
                cam.source_type = source_type
                cam.source_target_masked = masked_target
                cam.status = "CONNECTING"
                cam.last_seen_at = datetime.now(timezone.utc)

            sess = DetectionSession(
                session_id=session_id,
                camera_id=camera_id,
                source_type=source_type,
                source_masked=masked_target,
                model_name=model_info.get("model_name", "yolo11n.pt"),
                spatial_mode=self._state.spatial_mode,
                device=model_info.get("device", "cpu"),
                status="CONNECTING",
            )
            db.add(sess)
            commit_with_retry(db)
        except Exception as exc:
            db.rollback()
            logger.warning("Failed initializing DB session %s: %s", session_id, exc)
        finally:
            db.close()

    def _track_episode_events(self, session_id: str, activities: list[Any]) -> None:
        if not activities:
            return
        db = SessionLocal()
        changed = False
        try:
            now = datetime.now(timezone.utc)
            for act in activities:
                pair = (int(act.person_id), int(act.vehicle_id))
                state_val = act.state.value
                existing = self._active_episode_keys.get(pair)

                if state_val in ("PROXIMITY", "LOITERING", "INTERACTION_REVIEW", "ALERT"):
                    sev = "HIGH" if state_val in ("INTERACTION_REVIEW", "ALERT") else ("MEDIUM" if state_val == "LOITERING" else "LOW")
                    if existing is None:
                        ev_uid = f"evt_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                        self._active_episode_keys[pair] = (ev_uid, state_val)
                        db.add(
                            DetectionEventRecord(
                                event_uid=ev_uid,
                                session_id=session_id,
                                camera_id=self._state.camera_id,
                                person_track_id=act.person_id,
                                vehicle_track_id=act.vehicle_id,
                                event_type=act.activity_type,
                                state=state_val,
                                severity=sev,
                                proximity_duration_sec=float(act.duration_sec),
                                confidence=float(act.confidence),
                                spatial_method=str(act.method),
                                details_json=json.dumps(act.details or {}),
                            )
                        )
                        changed = True
                    elif existing[1] != state_val:
                        ev_uid = existing[0]
                        self._active_episode_keys[pair] = (ev_uid, state_val)
                        row = db.query(DetectionEventRecord).filter(DetectionEventRecord.event_uid == ev_uid).first()
                        if row:
                            row.state = state_val
                            row.severity = sev
                            row.event_type = act.activity_type
                            row.proximity_duration_sec = max(row.proximity_duration_sec or 0.0, float(act.duration_sec))
                            changed = True
                elif state_val == "RESOLVED" and existing is not None:
                    ev_uid = existing[0]
                    row = db.query(DetectionEventRecord).filter(DetectionEventRecord.event_uid == ev_uid).first()
                    if row:
                        row.state = "RESOLVED"
                        row.resolved_at = now
                        changed = True
                    self._active_episode_keys.pop(pair, None)

            if changed:
                commit_with_retry(db)
        except Exception as exc:
            db.rollback()
            logger.debug("Event batch write skipped: %s", exc)
        finally:
            db.close()

    def _flush_session_to_db(
        self,
        session_id: str,
        camera_id: str,
        final_status: str,
        force_tracks: bool = True,
        force_perf: bool = True,
    ) -> None:
        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            sess = db.query(DetectionSession).filter(DetectionSession.session_id == session_id).first()
            if sess:
                sess.status = final_status
                sess.total_frames = int(self._state.frame_id)
                sess.unique_vehicles = int(self._state.unique_vehicle_count)
                sess.unique_persons = int(self._state.unique_person_count)
                sess.total_alerts = int(self._session_alerts_count)
                sess.dropped_frames = int(self._state.dropped_frames)
                if self._session_fps_samples:
                    sess.avg_fps = round(sum(self._session_fps_samples) / len(self._session_fps_samples), 2)
                if self._session_inf_samples:
                    sess.avg_inference_ms = round(sum(self._session_inf_samples) / len(self._session_inf_samples), 2)
                if final_status in ("STOPPED", "COMPLETED", "ERROR"):
                    sess.ended_at = now

            cam = db.query(CameraRecord).filter(CameraRecord.camera_id == camera_id).first()
            if cam:
                cam.status = "OFFLINE" if final_status in ("STOPPED", "COMPLETED") else final_status
                cam.last_seen_at = now

            if force_tracks and self._track_cache:
                for (kind, tid), item in list(self._track_cache.items()):
                    if kind == "vehicle":
                        row = (
                            db.query(VehicleTrackRecord)
                            .filter(
                                VehicleTrackRecord.session_id == session_id,
                                VehicleTrackRecord.track_id == tid,
                            )
                            .first()
                        )
                        if row is None:
                            row = VehicleTrackRecord(
                                session_id=session_id,
                                camera_id=camera_id,
                                track_id=tid,
                                vehicle_class=item["class_name"],
                                confidence=item["confidence"],
                                first_seen_at=now,
                                last_seen_at=now,
                                duration_sec=float(item["visible_duration_sec"]),
                                movement_status=item["movement"],
                                is_parked=bool(item["is_parked"]),
                                bbox_json=json.dumps(item["bbox"]),
                            )
                            db.add(row)
                        else:
                            row.last_seen_at = now
                            row.duration_sec = max(row.duration_sec or 0.0, float(item["visible_duration_sec"]))
                            row.movement_status = item["movement"]
                            row.is_parked = bool(item["is_parked"])
                            row.confidence = float(item["confidence"])
                            row.bbox_json = json.dumps(item["bbox"])
                    else:
                        row = (
                            db.query(PersonTrackRecord)
                            .filter(
                                PersonTrackRecord.session_id == session_id,
                                PersonTrackRecord.track_id == tid,
                            )
                            .first()
                        )
                        if row is None:
                            row = PersonTrackRecord(
                                session_id=session_id,
                                camera_id=camera_id,
                                track_id=tid,
                                confidence=item["confidence"],
                                first_seen_at=now,
                                last_seen_at=now,
                                duration_sec=float(item["visible_duration_sec"]),
                                bbox_json=json.dumps(item["bbox"]),
                            )
                            db.add(row)
                        else:
                            row.last_seen_at = now
                            row.duration_sec = max(row.duration_sec or 0.0, float(item["visible_duration_sec"]))
                            row.confidence = float(item["confidence"])
                            row.bbox_json = json.dumps(item["bbox"])

            if force_perf and self._state.is_live_data:
                sys_usage = _sample_system_usage()
                db.add(
                    PerformanceMetricRecord(
                        session_id=session_id,
                        camera_id=camera_id,
                        capture_fps=float(self._state.capture_fps or 0.0),
                        processing_fps=float(self._state.fps or 0.0),
                        display_fps=float(self._state.display_fps or 0.0),
                        inference_ms=float(self._state.inference_ms or 0.0),
                        end_to_end_ms=float(self._state.end_to_end_ms or 0.0),
                        depth_ms=float(self._state.depth_latency_ms or 0.0),
                        dropped_frames=int(self._state.dropped_frames),
                        vehicle_count=int(self._state.vehicle_count or 0),
                        person_count=int(self._state.person_count or 0),
                        parked_vehicle_count=int(self._state.parked_vehicle_count or 0),
                        moving_vehicle_count=int(self._state.moving_vehicle_count or 0),
                        class_counts_json=json.dumps(self._state.class_counts),
                        cpu_percent=sys_usage["cpu_percent"],
                        ram_mb=sys_usage["ram_mb"],
                        gpu_percent=sys_usage["gpu_percent"],
                    )
                )

            commit_with_retry(db)
            self._persist_behavioral_db_batch(session_id, camera_id)
        except Exception as exc:
            db.rollback()
            logger.debug("Batch session DB flush failed: %s", exc)
        finally:
            db.close()

    def _persist_behavioral_db_batch(
        self,
        session_id: str,
        camera_id: str,
        frame_res: Any | None = None,
    ) -> None:
        """Persist parking sessions, associations, interaction events, timelines, & risk records in batches."""
        src = frame_res if frame_res is not None else self._state
        parking_items = list(src.parking_sessions)
        assoc_items = list(src.associations)
        beh_items = list(src.behavioral_events)
        if not (parking_items or assoc_items or beh_items):
            return
        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            for ps in parking_items:
                suid = f"{session_id}_v{ps['vehicle_id']}"
                row = db.query(ParkingSessionRecord).filter(ParkingSessionRecord.session_uid == suid).first()
                if row is None:
                    db.add(
                        ParkingSessionRecord(
                            session_uid=suid,
                            detection_session_id=session_id,
                            camera_id=camera_id,
                            vehicle_track_id=int(ps["vehicle_id"]),
                            vehicle_class=str(ps["vehicle_class"]),
                            state=str(ps["state"]),
                            zone_name=str(ps.get("zone_name", "monitored_area")),
                            parked_duration_sec=float(ps.get("parked_duration_sec", 0.0)),
                            was_occupied=bool(ps.get("was_occupied", False)),
                            had_interaction=bool(ps.get("had_interaction", False)),
                            bbox_json=json.dumps(ps.get("bbox", [])),
                        )
                    )
                else:
                    row.state = str(ps["state"])
                    row.zone_name = str(ps.get("zone_name", "monitored_area"))
                    row.parked_duration_sec = float(ps.get("parked_duration_sec", 0.0))
                    row.was_occupied = bool(ps.get("was_occupied", False))
                    row.had_interaction = bool(ps.get("had_interaction", False))
                    row.bbox_json = json.dumps(ps.get("bbox", []))
                    if ps.get("state") == "PARKED" and row.parked_at is None:
                        row.parked_at = now
                    elif ps.get("state") == "DEPARTING" and row.departed_at is None:
                        row.departed_at = now

            for a in assoc_items:
                if a.get("associated_vehicle_id") is None:
                    continue
                auid = f"{session_id}_p{a['person_id']}_v{a['associated_vehicle_id']}"
                row = db.query(PersonVehicleAssociationRecord).filter(PersonVehicleAssociationRecord.assoc_uid == auid).first()
                if row is None:
                    db.add(
                        PersonVehicleAssociationRecord(
                            assoc_uid=auid,
                            session_id=session_id,
                            camera_id=camera_id,
                            person_track_id=int(a["person_id"]),
                            vehicle_track_id=int(a["associated_vehicle_id"]),
                            vehicle_class=str(a.get("vehicle_class") or "vehicle"),
                            association_status=str(a.get("association_status", "OBSERVED_ARRIVAL")),
                            association_confidence=float(a.get("association_confidence", 0.0)),
                            last_interaction_ts=now,
                            evidence_json=json.dumps(a.get("evidence", [])),
                            is_active=True,
                        )
                    )
                else:
                    row.association_status = str(a.get("association_status", row.association_status))
                    row.association_confidence = float(a.get("association_confidence", row.association_confidence))
                    row.last_interaction_ts = now
                    row.evidence_json = json.dumps(a.get("evidence", []))

            for ev in beh_items:
                euid = f"{session_id}_{ev['event_uid']}"
                state_val = str(ev["state"])
                sev_val = str(ev["severity"])
                if state_val in ("NORMAL", "ASSOCIATED_VEHICLE_PARKED", "PERSON_SEPARATED") and sev_val == "GREEN":
                    continue
                row = db.query(InteractionEventRecord).filter(InteractionEventRecord.event_uid == euid).first()
                if row is None:
                    db.add(
                        InteractionEventRecord(
                            event_uid=euid,
                            session_id=session_id,
                            camera_id=camera_id,
                            person_track_id=int(ev["person_id"]),
                            previous_vehicle_id=ev.get("previous_vehicle_id"),
                            target_vehicle_id=int(ev["target_vehicle_id"]),
                            target_vehicle_class=str(ev.get("target_vehicle_class") or "vehicle"),
                            state=state_val,
                            severity=sev_val,
                            start_attempt_label=str(ev.get("start_attempt_label", "")),
                            interaction_duration_sec=float(ev.get("interaction_duration_sec", 0.0)),
                            repeated_count=int(ev.get("repeated_count", 0)),
                            pose_cues_json=json.dumps(ev.get("pose_cues", {})),
                            regions_json=json.dumps(ev.get("regions_contacted", [])),
                            confidence=float(ev.get("heuristic_risk_score", 0.0)) / 100.0,
                            evidence_reliability=str(ev.get("evidence_reliability", "MEDIUM")),
                            heuristic_risk_score=float(ev.get("heuristic_risk_score", 0.0)),
                            explanation=str(ev.get("explanation", "")),
                            resolved_at=now if state_val == "RESOLVED" else None,
                        )
                    )
                else:
                    row.state = state_val
                    row.severity = sev_val
                    row.start_attempt_label = str(ev.get("start_attempt_label", ""))
                    row.interaction_duration_sec = max(row.interaction_duration_sec or 0.0, float(ev.get("interaction_duration_sec", 0.0)))
                    row.repeated_count = max(row.repeated_count or 0, int(ev.get("repeated_count", 0)))
                    row.heuristic_risk_score = max(row.heuristic_risk_score or 0.0, float(ev.get("heuristic_risk_score", 0.0)))
                    row.explanation = str(ev.get("explanation", ""))
                    row.pose_cues_json = json.dumps(ev.get("pose_cues", {}))
                    row.regions_json = json.dumps(ev.get("regions_contacted", []))
                    if state_val == "RESOLVED":
                        row.resolved_at = now

                for step in ev.get("timeline", []):
                    tkey = (euid, f"{step.get('stage')}_{step.get('video_timestamp_sec')}")
                    if tkey not in self._saved_timeline_steps:
                        self._saved_timeline_steps.add(tkey)
                        db.add(
                            BehavioralTimelineRecord(
                                event_uid=euid,
                                session_id=session_id,
                                camera_id=camera_id,
                                person_track_id=int(ev["person_id"]),
                                vehicle_track_id=int(ev["target_vehicle_id"]),
                                step_time_iso=str(step.get("step_time", "")),
                                video_timestamp_sec=float(step.get("video_timestamp_sec", 0.0)),
                                stage=str(step.get("stage", "")),
                                description=str(step.get("description", "")),
                                severity=str(step.get("severity", "GREEN")),
                            )
                        )

                if sev_val in ("ORANGE", "RED") and self._saved_risk_keys.get(euid) != f"{sev_val}_{state_val}":
                    self._saved_risk_keys[euid] = f"{sev_val}_{state_val}"
                    db.add(
                        RiskAssessmentRecord(
                            assessment_uid=f"ra_{uuid.uuid4().hex[:10]}",
                            event_uid=euid,
                            session_id=session_id,
                            person_track_id=int(ev["person_id"]),
                            previous_vehicle_id=ev.get("previous_vehicle_id"),
                            target_vehicle_id=int(ev["target_vehicle_id"]),
                            heuristic_risk_score=float(ev.get("heuristic_risk_score", 0.0)),
                            severity=sev_val,
                            evidence_reliability=str(ev.get("evidence_reliability", "MEDIUM")),
                            factors_json=json.dumps([ev.get("start_attempt_label", "")]),
                            suppression_reasons_json=json.dumps([]),
                            explanation=str(ev.get("explanation", "")),
                        )
                    )

            commit_with_retry(db)
        except Exception as exc:
            db.rollback()
            logger.debug("Behavioral batch persist skipped: %s", exc)
        finally:
            db.close()

    def _broadcast_state_sync(self) -> None:
        sys_usage = _sample_system_usage()
        payload = {
            "type": "stats_update",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **self.get_status(),
            "system": sys_usage,
        }
        ws_manager.broadcast_sync("stats", payload)

    # ------------------------------------------------------------------
    # Status & Live Snapshot Accessors (Explicit Offline State)
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        s = self._state
        dur = (
            round(max(0.0, time.monotonic() - self._started_monotonic - self._paused_total_sec), 1)
            if s.running and self._started_monotonic > 0
            else s.session_duration_sec
        )
        return {
            "status": s.status,
            "status_message": s.status_message,
            "running": s.running,
            "paused": s.paused,
            "is_live_data": s.is_live_data,
            "session_id": s.session_id,
            "camera_id": s.camera_id,
            "source_type": s.source_type,
            "source_path": s.source_masked,
            "spatial_mode": s.spatial_mode,
            "show_depth_overlay": s.show_depth_overlay,
            "show_boxes": s.show_boxes,
            "show_track_ids": s.show_track_ids,
            "show_association_lines": s.show_association_lines,
            "show_behavior_overlays": s.show_behavior_overlays,
            "pose_enabled": s.pose_enabled,
            "playback_speed": s.playback_speed,
            "frame_skip": s.frame_skip,
            "performance_profile": s.performance_profile,
            "active_model": s.active_model,
            "device": s.device,
            "frame_id": s.frame_id,
            "frame_width": s.frame_width,
            "frame_height": s.frame_height,
            "capture_fps": s.capture_fps if s.is_live_data else None,
            "fps": s.fps if s.is_live_data else None,
            "display_fps": s.display_fps if s.is_live_data else None,
            "inference_ms": s.inference_ms if s.is_live_data else None,
            "end_to_end_ms": s.end_to_end_ms if s.is_live_data else None,
            "depth_latency_ms": s.depth_latency_ms,
            "depth_available": s.depth_available,
            "depth_fallback_reason": s.depth_fallback_reason,
            "dropped_frames": s.dropped_frames,
            "reconnect_attempt": s.reconnect_attempt,
            "person_count": s.person_count if s.is_live_data else None,
            "vehicle_count": s.vehicle_count if s.is_live_data else None,
            "parked_vehicle_count": s.parked_vehicle_count if s.is_live_data else None,
            "moving_vehicle_count": s.moving_vehicle_count if s.is_live_data else None,
            "unique_vehicle_count": s.unique_vehicle_count,
            "unique_person_count": s.unique_person_count,
            "active_proximity_count": s.active_proximity_count if s.is_live_data else 0,
            "class_counts": dict(s.class_counts),
            "recording_active": s.recording_active,
            "recording_url": f"/{s.recording_path}" if s.recording_path else None,
            "started_at": s.started_at_iso,
            "session_duration_sec": dur,
            "last_error": sanitize_source_url(s.last_error) if s.last_error else None,
            "behavioral_summary": dict(s.behavioral_summary) if s.is_live_data else {},
            "pose_status": dict(s.pose_status),
            "action_classifier_status": dict(s.action_classifier_status),
        }

    def get_live_detections_snapshot(self) -> dict[str, Any]:
        return {
            **self.get_status(),
            "detections": list(self._state.detections) if self._state.is_live_data else [],
            "active_events": list(self._state.active_events) if self._state.is_live_data else [],
            "associations": list(self._state.associations) if self._state.is_live_data else [],
            "behavioral_events": list(self._state.behavioral_events) if self._state.is_live_data else [],
            "parking_sessions": list(self._state.parking_sessions) if self._state.is_live_data else [],
        }

    # ------------------------------------------------------------------
    # Offline Uploaded Video Processing (Independent Session & Cancel)
    # ------------------------------------------------------------------

    def enqueue_video_processing(
        self,
        source_path: Path,
        filename: str,
        spatial_mode: str = "adaptive_perspective",
    ) -> dict[str, Any]:
        job_uid = f"job_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        session_id = f"vidsess_{job_uid}"
        out_dir = config_manager.results_dir / "processed_videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{job_uid}_processed.mp4"

        rel_src = str(source_path.relative_to(config_manager.root_dir)).replace("\\", "/")
        rel_out = str(out_path.relative_to(config_manager.root_dir)).replace("\\", "/")

        db = SessionLocal()
        try:
            job = VideoJob(
                job_uid=job_uid,
                session_id=session_id,
                filename=filename,
                source_path=rel_src,
                processed_path=rel_out,
                status="QUEUED",
                spatial_mode=spatial_mode,
            )
            db.add(job)
            commit_with_retry(db)
            db.refresh(job)
            job_dict = {
                "job_uid": job.job_uid,
                "session_id": job.session_id,
                "filename": job.filename,
                "status": job.status,
                "progress_pct": job.progress_pct,
                "spatial_mode": job.spatial_mode,
                "source_url": f"/{rel_src}",
                "processed_url": f"/{rel_out}",
            }
        finally:
            db.close()

        t = threading.Thread(
            target=self._process_video_job,
            args=(job_uid, session_id, source_path, out_path, spatial_mode),
            daemon=True,
            name=f"vg-video-{job_uid}",
        )
        t.start()
        return job_dict

    def cancel_video_job(self, job_uid: str) -> dict[str, Any]:
        with self._job_lock:
            self._cancelled_jobs.add(job_uid)
        self._update_job_db(job_uid, status="CANCELLED", error_message="Cancelled by user.")
        return {"job_uid": job_uid, "status": "CANCELLED"}

    def _process_video_job(
        self,
        job_uid: str,
        session_id: str,
        source_path: Path,
        out_path: Path,
        spatial_mode: str,
    ) -> None:
        self._update_job_db(job_uid, status="PROCESSING", progress_pct=1.0)
        vs = VideoSource(str(source_path))
        if not vs.open():
            self._update_job_db(job_uid, status="FAILED", error_message="Could not open uploaded video.")
            return

        total_frames = max(1, vs.total_frames)
        fps_out = vs.fps if 5.0 <= vs.fps <= 60.0 else 20.0
        self._update_job_db(job_uid, total_frames=total_frames)

        writer: BrowserCompatibleVideoWriter | None = None
        idx = 0
        fps_samples: list[float] = []
        alerts_total = 0
        proximate_events_total = 0
        rejected_false_alarms = 0
        timeline: list[dict[str, Any]] = []
        class_max: dict[str, int] = {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
        unique_vehicles_final = 0
        unique_persons_final = 0

        try:
            with self._pipeline_lock:
                # Use a dedicated isolated SurveillancePipeline instance or reset cleanly so uploaded
                # video does not collide with live camera tracking if configured on shared singleton.
                s = config_manager.get_settings(masked=False)
                job_pipeline = SurveillancePipeline(
                    model_path=s.get("active_model", "models/yolo11n.pt"),
                    use_custom_if_available=bool(s.get("use_custom_if_available", False)),
                    device=s.get("device", "auto"),
                    confidence_threshold=float(s.get("confidence_threshold", 0.40)),
                    iou_threshold=float(s.get("iou_threshold", 0.50)),
                    imgsz=int(s.get("imgsz", 640)),
                    tracking_enabled=bool(s.get("tracking_enabled", True)),
                    spatial_mode=spatial_mode,
                    fixed_distance_px=float(s.get("fixed_distance_px", 120.0)),
                    adaptive_distance_ratio=float(s.get("adaptive_distance_ratio", 0.95)),
                    depth_model_id=s.get("depth_model_id", "Intel/dpt-large"),
                    depth_interval_frames=int(s.get("depth_interval_frames", 5)),
                    depth_diff_threshold=float(s.get("depth_diff_threshold", 0.18)),
                    proximity_warning_sec=float(s.get("proximity_warning_sec", 3.0)),
                    loitering_warning_sec=float(s.get("loitering_warning_sec", 10.0)),
                    extended_interaction_sec=float(s.get("extended_interaction_sec", 20.0)),
                    alert_cooldown_sec=float(s.get("alert_cooldown_sec", 30.0)),
                    parked_window_sec=float(s.get("parked_window_sec", 4.0)),
                    parking_confirmation_sec=float(s.get("parking_confirmation_sec", 5.0)),
                    person_separation_sec=float(s.get("person_separation_sec", 2.0)),
                    other_vehicle_proximity_sec=float(s.get("other_vehicle_proximity_sec", 3.0)),
                    continuous_interaction_sec=float(s.get("continuous_interaction_sec", 5.0)),
                    repeated_interaction_window_sec=float(s.get("repeated_interaction_window_sec", 15.0)),
                    pre_event_sec=float(s.get("pre_event_sec", 10.0)),
                    post_event_sec=float(s.get("post_event_sec", 10.0)),
                    post_event_frames=max(0, int(float(s.get("post_event_sec", 10.0)) * fps_out)),
                    pose_enabled=bool(s.get("pose_enabled", True)),
                    pose_model_path=str(s.get("pose_model", "models/yolo11n-pose.pt")),
                    pose_min_confidence=float(s.get("pose_min_confidence", 0.35)),
                    evidence_dir=str(config_manager.evidence_dir),
                    on_alert_callback=_save_alert_to_db,
                )
                job_pipeline.configure(parking_zones=list(s.get("parking_zones", []) or []))

            sample_stride = max(1, int(round(fps_out / 2.0)))
            show_boxes = bool(s.get("show_boxes", True))
            show_track_ids = bool(s.get("show_track_ids", True))
            show_assoc_lines = bool(s.get("show_association_lines", True))
            show_beh_ov = bool(s.get("show_behavior_overlays", True))
            last_res = None

            while True:
                with self._job_lock:
                    if job_uid in self._cancelled_jobs:
                        self._update_job_db(job_uid, status="CANCELLED", error_message="Cancelled by user.")
                        return

                ok, frame = vs.read_frame()
                if not ok or frame is None:
                    break

                ts = idx / max(vs.fps, 1.0)
                res = job_pipeline.process_frame(
                    frame=frame,
                    frame_index=idx,
                    timestamp_sec=ts,
                    camera_id=f"upload-{job_uid[-6:]}",
                    session_id=session_id,
                    mode_override=spatial_mode,
                    show_depth_overlay=(spatial_mode == "depth_verification"),
                    show_boxes=show_boxes,
                    show_track_ids=show_track_ids,
                    show_association_lines=show_assoc_lines,
                    show_behavior_overlays=show_beh_ov,
                    render_overlay=True,
                    emit_alerts=True,
                )
                last_res = res
                out_frame = res.annotated_frame if res.annotated_frame is not None else frame
                if writer is None:
                    h, w = out_frame.shape[:2]
                    writer = BrowserCompatibleVideoWriter(out_path, width=w, height=h, fps=fps_out)
                writer.write(out_frame)

                if res.alerts_generated or (res.behavioral_events and idx % 20 == 0):
                    self._persist_behavioral_db_batch(session_id, f"upload-{job_uid[-6:]}", frame_res=res)

                fps_samples.append(res.fps)
                alerts_total += len(res.alerts_generated)
                proximate_events_total += sum(1 for p in res.proximities if p.is_proximate)
                rejected_false_alarms += sum(
                    1 for p in res.proximities if (p.rejected_by_depth or p.rejected_by_perspective)
                )
                unique_vehicles_final = max(unique_vehicles_final, res.unique_vehicle_count)
                unique_persons_final = max(unique_persons_final, res.unique_person_count)
                for k, cnt in res.class_counts.items():
                    if cnt > class_max.get(k, 0):
                        class_max[k] = cnt

                if idx % sample_stride == 0:
                    timeline.append(
                        {
                            "timestamp_sec": round(ts, 2),
                            "frame": idx,
                            "vehicles": res.vehicle_count,
                            "parked_vehicles": res.parked_vehicle_count,
                            "persons": res.person_count,
                            "fps": round(res.fps, 1),
                            "alerts": len(res.alerts_generated),
                            "behavioral_events": len(res.behavioral_events),
                        }
                    )

                idx += 1
                if idx % 10 == 0 or idx == total_frames:
                    pct = min(99.0, (idx / max(1, total_frames)) * 100.0)
                    self._update_job_db(
                        job_uid,
                        processed_frames=idx,
                        progress_pct=round(pct, 1),
                        avg_fps=round(sum(fps_samples) / max(1, len(fps_samples)), 2),
                        alerts_count=alerts_total,
                    )

            job_pipeline.alert_manager.flush_pending_clips()
            if last_res is not None:
                self._persist_behavioral_db_batch(session_id, f"upload-{job_uid[-6:]}", frame_res=last_res)
            avg_fps = round(sum(fps_samples) / max(1, len(fps_samples)), 2)
            summary = {
                "processed_frames": idx,
                "avg_fps": avg_fps,
                "alerts_triggered": alerts_total,
                "proximate_frame_pairs": proximate_events_total,
                "rejected_false_alarms": rejected_false_alarms,
                "unique_vehicles": unique_vehicles_final,
                "unique_persons": unique_persons_final,
                "peak_class_counts": class_max,
                "spatial_mode": spatial_mode,
                "timeline": timeline[-400:],
                "behavioral_summary": dict(last_res.behavioral_summary) if last_res else {},
                "behavioral_events": list(last_res.behavioral_events[-25:]) if last_res else [],
                "pose_status": dict(last_res.pose_status) if last_res else {},
                "action_classifier_status": dict(last_res.action_classifier_status) if last_res else {},
            }
            self._update_job_db(
                job_uid,
                status="COMPLETED",
                progress_pct=100.0,
                processed_frames=idx,
                avg_fps=avg_fps,
                alerts_count=alerts_total,
                summary_json=json.dumps(summary),
                completed_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.exception("Video processing failed for %s: %s", job_uid, exc)
            self._update_job_db(job_uid, status="FAILED", error_message=str(exc))
        finally:
            with self._job_lock:
                self._cancelled_jobs.discard(job_uid)
            if writer is not None:
                writer.close()
            vs.release()

    def _update_job_db(self, job_uid: str, **fields: Any) -> None:
        db = SessionLocal()
        try:
            job = db.query(VideoJob).filter(VideoJob.job_uid == job_uid).first()
            if job:
                for k, v in fields.items():
                    setattr(job, k, v)
                commit_with_retry(db)
        except Exception:
            db.rollback()
        finally:
            db.close()

    def analyze_single_frame_depth(
        self, frame_bgr: np.ndarray, depth_diff_threshold: float | None = None
    ) -> dict[str, Any]:
        """Run YOLO11 + Intel/dpt-large + 3D Depth Verification on a single BGR frame with fallback notice."""
        with self._pipeline_lock:
            pipeline = self.get_pipeline()
            if depth_diff_threshold is not None:
                pipeline.depth_analyzer.depth_diff_threshold = float(depth_diff_threshold)

            detections = pipeline.detector.detect(frame_bgr)
            from computer_vision.types import TrackedObject

            tracks = [
                TrackedObject(
                    track_id=i + 1,
                    class_id=d.class_id,
                    class_name=d.class_name,
                    bbox=d.bbox,
                    confidence=d.confidence,
                    is_parked=d.is_vehicle,
                )
                for i, d in enumerate(detections)
            ]
            persons = [t for t in tracks if t.is_person]
            vehicles = [t for t in tracks if t.is_vehicle]

            depth_map = None
            depth_colormap = None
            latency_ms = 0.0
            fallback_reason: str | None = None
            try:
                depth_map, depth_colormap, latency_ms, _ = pipeline.depth_estimator.estimate_depth_map(
                    frame_bgr, frame_index=0, force=True
                )
            except Exception as exc:
                fallback_reason = (
                    f"Depth model unavailable ({type(exc).__name__}); showing Adaptive Perspective fallback"
                )

            h = frame_bgr.shape[0]
            fixed_res = pipeline.fixed_analyzer.evaluate_frame(persons, vehicles)
            adapt_res = pipeline.adaptive_analyzer.evaluate_frame(persons, vehicles, frame_height=h)
            depth_res = pipeline.depth_analyzer.evaluate_frame(
                persons, vehicles, depth_map=depth_map, frame_height=h
            )

            annotated = pipeline._draw_overlay(
                frame=frame_bgr,
                tracks=tracks,
                proximities=depth_res,
                activities=[],
                fps=0.0,
                mode_label="depth_verification",
                depth_colormap=depth_colormap,
                show_depth_overlay=False,
            )

            return {
                "original_b64": _encode_jpeg_b64(annotated, quality=88),
                "depth_heatmap_b64": _encode_jpeg_b64(depth_colormap, quality=88)
                if depth_colormap is not None
                else None,
                "depth_available": depth_map is not None,
                "depth_fallback_reason": fallback_reason,
                "depth_latency_ms": round(latency_ms, 2),
                "depth_note": "Values represent normalized inverse relative depth [0=far, 1=near], not metric meters.",
                "objects": [
                    {
                        "id": t.track_id,
                        "label": t.label_tag,
                        "class_name": t.class_name,
                        "confidence": round(t.confidence, 3),
                        "relative_depth": round(t.relative_depth, 4)
                        if t.relative_depth is not None
                        else None,
                    }
                    for t in tracks
                ],
                "comparisons": {
                    "fixed_2d": [r.to_dict() for r in fixed_res],
                    "adaptive_perspective": [r.to_dict() for r in adapt_res],
                    "depth_verification": [r.to_dict() for r in depth_res],
                },
            }


detection_service = DetectionService()
