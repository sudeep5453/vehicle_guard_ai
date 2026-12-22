"""Pydantic request and response validation schemas for VEHICLE GUARD AI API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class DetectionStartRequest(BaseModel):
    source_type: Literal["webcam", "browser_webcam", "demo", "uploaded", "local", "rtsp"] = "webcam"
    source_path: Optional[str] = None
    camera_id: str = "cam-01"
    spatial_mode: Optional[
        Literal["fixed_2d", "adaptive_perspective", "depth_verification", "comparison"]
    ] = None
    show_depth_overlay: bool = False
    playback_speed: float = Field(default=1.0, ge=0.25, le=4.0)
    performance_profile: Optional[Literal["low_end", "balanced", "high_accuracy"]] = None
    model_name: Optional[str] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou_threshold: Optional[float] = Field(default=None, ge=0.10, le=0.95)
    imgsz: Optional[int] = Field(default=None, ge=256, le=1280)
    tracking_enabled: Optional[bool] = None
    loop_video: bool = False
    show_boxes: bool = True
    show_track_ids: bool = True
    show_association_lines: bool = True
    show_behavior_overlays: bool = True
    pose_enabled: Optional[bool] = None


class DetectionControlRequest(BaseModel):
    action: Literal[
        "play",
        "pause",
        "resume",
        "restart",
        "set_speed",
        "set_mode",
        "toggle_depth",
        "toggle_boxes",
        "toggle_track_ids",
        "toggle_association_lines",
        "toggle_behavior_overlays",
        "toggle_pose",
        "update_thresholds",
        "set_profile",
    ]
    playback_speed: Optional[float] = Field(default=None, ge=0.25, le=4.0)
    spatial_mode: Optional[
        Literal["fixed_2d", "adaptive_perspective", "depth_verification", "comparison"]
    ] = None
    show_depth_overlay: Optional[bool] = None
    show_boxes: Optional[bool] = None
    show_track_ids: Optional[bool] = None
    show_association_lines: Optional[bool] = None
    show_behavior_overlays: Optional[bool] = None
    pose_enabled: Optional[bool] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou_threshold: Optional[float] = Field(default=None, ge=0.10, le=0.95)
    imgsz: Optional[int] = Field(default=None, ge=256, le=1280)
    tracking_enabled: Optional[bool] = None
    active_model: Optional[str] = None
    performance_profile: Optional[Literal["low_end", "balanced", "high_accuracy"]] = None
    frame_skip: Optional[int] = Field(default=None, ge=1, le=10)


class BrowserFrameRequest(BaseModel):
    frame_b64: str = Field(..., min_length=20)
    camera_id: Optional[str] = None
    session_id: Optional[str] = None
    timestamp_ms: Optional[float] = None


class CameraCreateRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    source_type: Literal["webcam", "browser_webcam", "rtsp", "local", "demo"] = "webcam"
    source_target: str = ""


class AlertReviewRequest(BaseModel):
    review_status: Literal["PENDING_REVIEW", "CONFIRMED_SUSPICIOUS", "DISMISSED_FALSE_ALARM"]
    feedback_category: Optional[str] = None
    reviewer_notes: str = ""


class DatasetDownloadRequest(BaseModel):
    dataset: Literal["demo", "meva", "virat", "all"] = "demo"
    max_videos: int = Field(default=3, ge=1, le=25)
    target_frames: int = Field(default=1500, ge=100, le=27000)


class AnnotationReviewUpdate(BaseModel):
    event_label: Literal[
        "Normal activity",
        "Walking past a vehicle",
        "Person near parked vehicle",
        "Prolonged loitering",
        "Vehicle interaction",
        "Suspected theft attempt",
        "Suspected vandalism",
        "Unknown activity",
    ]
    review_status: Literal["PENDING", "APPROVED", "REJECTED"]
    reviewer_notes: str = ""


class TrainingStartRequest(BaseModel):
    base_model: Literal["yolo11n.pt", "yolo11s.pt", "best.pt"] = "yolo11n.pt"
    epochs: int = Field(default=50, ge=1, le=200)
    imgsz: int = Field(default=640, ge=320, le=1280)
    batch_size: int | Literal["auto"] = "auto"
    optimizer: Literal["AdamW", "SGD", "auto"] = "AdamW"
    patience: int = Field(default=10, ge=2, le=50)
    resume: bool = False


class CheckpointSelectRequest(BaseModel):
    model_name: Literal["yolo11n.pt", "yolo11s.pt", "best.pt"]


class SettingsUpdateRequest(BaseModel):
    device: Optional[Literal["auto", "cpu", "cuda"]] = None
    active_model: Optional[str] = None
    use_custom_if_available: Optional[bool] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou_threshold: Optional[float] = Field(default=None, ge=0.10, le=0.95)
    imgsz: Optional[int] = Field(default=None, ge=256, le=1280)
    tracking_enabled: Optional[bool] = None
    performance_profile: Optional[Literal["low_end", "balanced", "high_accuracy"]] = None
    frame_skip: Optional[int] = Field(default=None, ge=1, le=10)
    show_boxes: Optional[bool] = None
    show_track_ids: Optional[bool] = None
    show_association_lines: Optional[bool] = None
    show_behavior_overlays: Optional[bool] = None
    pose_enabled: Optional[bool] = None
    pose_min_confidence: Optional[float] = Field(default=None, ge=0.1, le=0.9)
    parking_confirmation_sec: Optional[float] = Field(default=None, ge=1.0, le=60.0)
    person_separation_sec: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    other_vehicle_proximity_sec: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    continuous_interaction_sec: Optional[float] = Field(default=None, ge=1.0, le=60.0)
    repeated_interaction_window_sec: Optional[float] = Field(default=None, ge=2.0, le=120.0)
    parking_zones: Optional[list[dict]] = None
    spatial_mode: Optional[
        Literal["fixed_2d", "adaptive_perspective", "depth_verification", "comparison"]
    ] = None
    fixed_distance_px: Optional[float] = Field(default=None, ge=20.0, le=800.0)
    adaptive_distance_ratio: Optional[float] = Field(default=None, ge=0.2, le=3.0)
    depth_diff_threshold: Optional[float] = Field(default=None, ge=0.02, le=0.8)
    depth_interval_frames: Optional[int] = Field(default=None, ge=1, le=30)
    proximity_warning_sec: Optional[float] = Field(default=None, ge=0.5, le=60.0)
    loitering_warning_sec: Optional[float] = Field(default=None, ge=1.0, le=120.0)
    extended_interaction_sec: Optional[float] = Field(default=None, ge=2.0, le=300.0)
    alert_cooldown_sec: Optional[float] = Field(default=None, ge=1.0, le=300.0)
    parked_window_sec: Optional[float] = Field(default=None, ge=1.0, le=60.0)
    pre_event_sec: Optional[float] = Field(default=None, ge=1.0, le=30.0)
    post_event_sec: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    reconnect_max_attempts: Optional[int] = Field(default=None, ge=1, le=20)
    reconnect_backoff_sec: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    audio_alerts_enabled: Optional[bool] = None
    save_snapshots: Optional[bool] = None
    save_clips: Optional[bool] = None
    evidence_retention_days: Optional[int] = Field(default=None, ge=1, le=365)
    camera_id: Optional[str] = None
    rtsp_url: Optional[str] = None


class EvaluateRequest(BaseModel):
    max_samples: int = Field(default=150, ge=20, le=5000)
    run_depth: bool = True
