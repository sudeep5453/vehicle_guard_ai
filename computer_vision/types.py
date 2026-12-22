"""Shared data types, class mappings, and state definitions for Vehicle Guard AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

CUSTOM_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "car",
    2: "motorcycle",
    3: "truck",
    4: "bus",
    5: "bicycle",
}

# Mapping from standard 80-class COCO IDs to our 6 custom surveillance classes
COCO_TO_CUSTOM_CLASS_ID: dict[int, int] = {
    0: 0,  # person -> person
    2: 1,  # car -> car
    3: 2,  # motorcycle -> motorcycle
    7: 3,  # truck -> truck
    5: 4,  # bus -> bus
    1: 5,  # bicycle -> bicycle
}

COCO_TARGET_IDS: list[int] = sorted(COCO_TO_CUSTOM_CLASS_ID.keys())

PERSON_CLASS_ID = 0
VEHICLE_CLASS_IDS: frozenset[int] = frozenset({1, 2, 3, 4, 5})


class SpatialMethod(str, Enum):
    FIXED_2D = "fixed_2d"
    ADAPTIVE_PERSPECTIVE = "adaptive_perspective"
    DEPTH_VERIFICATION = "depth_verification"
    COMPARISON = "comparison"


class ActivityState(str, Enum):
    NORMAL = "NORMAL"
    PROXIMITY = "PROXIMITY"
    LOITERING = "LOITERING"
    INTERACTION_REVIEW = "INTERACTION_REVIEW"
    ALERT = "ALERT"
    RESOLVED = "RESOLVED"


class VehicleLifecycleState(str, Enum):
    ENTERING = "ENTERING"
    MOVING = "MOVING"
    STOPPING = "STOPPING"
    PARKED = "PARKED"
    OCCUPIED = "OCCUPIED"
    INTERACTION = "INTERACTION"
    DEPARTING = "DEPARTING"
    LOST = "LOST"


class CrossVehicleState(str, Enum):
    NORMAL = "NORMAL"
    ASSOCIATED_VEHICLE_PARKED = "ASSOCIATED_VEHICLE_PARKED"
    PERSON_SEPARATED = "PERSON_SEPARATED"
    APPROACHING_OTHER_VEHICLE = "APPROACHING_OTHER_VEHICLE"
    OTHER_VEHICLE_PROXIMITY = "OTHER_VEHICLE_PROXIMITY"
    PHYSICAL_INTERACTION = "PHYSICAL_INTERACTION"
    POSSIBLE_START_ATTEMPT = "POSSIBLE_START_ATTEMPT"
    VEHICLE_MOVEMENT_DETECTED = "VEHICLE_MOVEMENT_DETECTED"
    HIGH_PRIORITY_REVIEW = "HIGH_PRIORITY_REVIEW"
    RESOLVED = "RESOLVED"


class SeverityLevel(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ORANGE = "ORANGE"
    RED = "RED"


SEVERITY_COLORS_BGR: dict[SeverityLevel, tuple[int, int, int]] = {
    SeverityLevel.GREEN: (80, 200, 80),
    SeverityLevel.YELLOW: (0, 215, 255),
    SeverityLevel.ORANGE: (0, 140, 255),
    SeverityLevel.RED: (35, 35, 255),
}

SEVERITY_COLORS_HEX: dict[SeverityLevel, str] = {
    SeverityLevel.GREEN: "#22c55e",
    SeverityLevel.YELLOW: "#eab308",
    SeverityLevel.ORANGE: "#f97316",
    SeverityLevel.RED: "#ef4444",
}


STATE_COLORS_BGR: dict[ActivityState, tuple[int, int, int]] = {
    ActivityState.NORMAL: (80, 200, 80),           # Green
    ActivityState.PROXIMITY: (0, 215, 255),        # Yellow
    ActivityState.LOITERING: (0, 140, 255),        # Orange
    ActivityState.INTERACTION_REVIEW: (45, 45, 240),  # Red
    ActivityState.ALERT: (35, 35, 255),            # Bright Red
    ActivityState.RESOLVED: (200, 190, 60),        # Cyan-Blue Resolved
}

STATE_COLORS_HEX: dict[ActivityState, str] = {
    ActivityState.NORMAL: "#22c55e",
    ActivityState.PROXIMITY: "#eab308",
    ActivityState.LOITERING: "#f97316",
    ActivityState.INTERACTION_REVIEW: "#ef4444",
    ActivityState.ALERT: "#dc2626",
    ActivityState.RESOLVED: "#38bdf8",
}


@dataclass(slots=True)
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float

    @property
    def is_person(self) -> bool:
        return self.class_id == PERSON_CLASS_ID

    @property
    def is_vehicle(self) -> bool:
        return self.class_id in VEHICLE_CLASS_IDS


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    is_confirmed: bool = True
    is_parked: bool = False
    parked_duration_sec: float = 0.0
    speed_px_per_sec: float = 0.0
    movement_status: str = "moving"
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    visible_duration_sec: float = 0.0
    age_frames: int = 1
    time_since_update_sec: float = 0.0
    recovered_from_occlusion: bool = False
    relative_depth: float | None = None
    history: list[tuple[float, float, float]] = field(default_factory=list)  # (ts, cx, cy)
    velocity: tuple[float, float] = (0.0, 0.0)
    appearance: np.ndarray | None = None

    @property
    def is_person(self) -> bool:
        return self.class_id == PERSON_CLASS_ID

    @property
    def is_vehicle(self) -> bool:
        return self.class_id in VEHICLE_CLASS_IDS

    @property
    def label_tag(self) -> str:
        prefix = "P" if self.is_person else "V"
        return f"{prefix}{self.track_id}"


@dataclass(slots=True)
class SpatialProximityResult:
    person_id: int
    vehicle_id: int
    method: str
    is_proximate: bool
    distance_px: float
    threshold_px: float
    normalized_distance: float
    perspective_scale: float = 1.0
    person_relative_depth: float | None = None
    vehicle_relative_depth: float | None = None
    depth_difference: float | None = None
    rejected_by_perspective: bool = False
    rejected_by_depth: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "vehicle_id": self.vehicle_id,
            "method": self.method,
            "is_proximate": self.is_proximate,
            "distance_px": round(self.distance_px, 2),
            "threshold_px": round(self.threshold_px, 2),
            "normalized_distance": round(self.normalized_distance, 4),
            "perspective_scale": round(self.perspective_scale, 4),
            "person_relative_depth": (
                round(self.person_relative_depth, 4)
                if self.person_relative_depth is not None
                else None
            ),
            "vehicle_relative_depth": (
                round(self.vehicle_relative_depth, 4)
                if self.vehicle_relative_depth is not None
                else None
            ),
            "depth_difference": (
                round(self.depth_difference, 4)
                if self.depth_difference is not None
                else None
            ),
            "rejected_by_perspective": self.rejected_by_perspective,
            "rejected_by_depth": self.rejected_by_depth,
            "reason": self.reason,
        }


@dataclass
class ActivityStatus:
    pair_key: tuple[int, int]
    person_id: int
    vehicle_id: int
    state: ActivityState
    activity_type: str
    duration_sec: float
    approach_count: int
    confidence: float
    method: str
    is_parked_vehicle: bool
    alert_triggered: bool = False
    snapshot_path: str | None = None
    clip_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "vehicle_id": self.vehicle_id,
            "state": self.state.value,
            "activity_type": self.activity_type,
            "duration_sec": round(self.duration_sec, 2),
            "approach_count": self.approach_count,
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "is_parked_vehicle": self.is_parked_vehicle,
            "alert_triggered": self.alert_triggered,
            "color": STATE_COLORS_HEX[self.state],
            "details": self.details,
        }


@dataclass
class FrameResult:
    frame_index: int
    timestamp_sec: float
    fps: float
    inference_ms: float
    person_count: int
    vehicle_count: int
    parked_vehicle_count: int
    tracks: list[TrackedObject]
    proximities: list[SpatialProximityResult]
    activities: list[ActivityStatus]
    alerts_generated: list[dict[str, Any]]
    method_comparisons: dict[str, list[SpatialProximityResult]] = field(default_factory=dict)
    depth_available: bool = False
    depth_latency_ms: float = 0.0
    depth_fallback_reason: str | None = None
    frame_width: int = 0
    frame_height: int = 0
    moving_vehicle_count: int = 0
    unique_vehicle_count: int = 0
    unique_person_count: int = 0
    class_counts: dict[str, int] = field(
        default_factory=lambda: {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
    )
    behavioral_summary: dict[str, Any] = field(default_factory=dict)
    associations: list[dict[str, Any]] = field(default_factory=list)
    behavioral_events: list[dict[str, Any]] = field(default_factory=list)
    parking_sessions: list[dict[str, Any]] = field(default_factory=list)
    pose_status: dict[str, Any] = field(default_factory=dict)
    action_classifier_status: dict[str, Any] = field(default_factory=dict)
    annotated_frame: np.ndarray | None = None
    depth_colormap: np.ndarray | None = None
