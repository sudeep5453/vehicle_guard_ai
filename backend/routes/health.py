"""Health check, dashboard overview, and DB-backed analytics endpoints."""

from __future__ import annotations

import json
import platform
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.config import config_manager
from backend.database import (
    AlertRecord,
    DetectionSession,
    HumanReviewRecord,
    InteractionEventRecord,
    ParkingSessionRecord,
    PerformanceMetricRecord,
    PersonVehicleAssociationRecord,
    VehicleTrackRecord,
    VideoJob,
    get_db,
)
from backend.services.detection_service import detection_service
from backend.services.ws_manager import ws_manager
from computer_vision.action_recognition import TemporalActionClassifier
from computer_vision.detector import get_hardware_info

router = APIRouter(prefix="/api", tags=["Health & Dashboard"])

_PROCESS_START = time.monotonic()


def _parse_range_start(time_range: str) -> datetime:
    now = datetime.now(timezone.utc)
    key = (time_range or "15m").strip().lower()
    if key == "5m":
        return now - timedelta(minutes=5)
    if key == "15m":
        return now - timedelta(minutes=15)
    if key == "1h":
        return now - timedelta(hours=1)
    if key == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if key == "7d":
        return now - timedelta(days=7)
    return now - timedelta(minutes=15)


@router.get("/health")
def health_check() -> dict[str, Any]:
    settings = config_manager.get_settings()
    model_path = Path(settings["active_model"])
    return {
        "status": "ok",
        "app": "VEHICLE GUARD AI",
        "institution": "Vasireddy Venkatadri Institute of Technology (VVIT)",
        "department": "Department of Artificial Intelligence and Data Science",
        "batch": "A9",
        "uptime_sec": round(time.monotonic() - _PROCESS_START, 1),
        "python_version": platform.python_version(),
        "hardware": get_hardware_info(),
        "models": {
            "yolo11n_exists": (config_manager.models_dir / "yolo11n.pt").exists(),
            "yolo11s_exists": (config_manager.models_dir / "yolo11s.pt").exists(),
            "best_exists": (config_manager.models_dir / "best.pt").exists(),
            "dpt_large_exists": (config_manager.models_dir / "dpt-large" / "config.json").exists(),
            "active_model": str(model_path),
        },
        "websocket_clients": ws_manager.client_counts(),
    }


@router.get("/dashboard")
def get_dashboard(db: Session = Depends(get_db)) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    todays_alerts = (
        db.query(AlertRecord)
        .filter(AlertRecord.created_at >= start_of_day)
        .count()
    )
    pending_alerts = (
        db.query(AlertRecord)
        .filter(AlertRecord.review_status == "PENDING_REVIEW")
        .count()
    )
    total_alerts = db.query(AlertRecord).count()

    recent_rows = (
        db.query(AlertRecord)
        .order_by(AlertRecord.id.desc())
        .limit(12)
        .all()
    )
    completed_jobs = db.query(VideoJob).filter(VideoJob.status == "COMPLETED").count()
    total_sessions = db.query(DetectionSession).count()
    live_status = detection_service.get_status()
    is_live = bool(live_status.get("is_live_data"))
    live_beh = live_status.get("behavioral_summary") or {}
    clf_status = live_status.get("action_classifier_status") or TemporalActionClassifier().get_status()
    pose_status = live_status.get("pose_status") or {
        "enabled": bool(config_manager.get_settings().get("pose_enabled", True)),
        "available": (config_manager.models_dir / "yolo11n-pose.pt").exists(),
        "model": str(config_manager.get_settings().get("pose_model", "models/yolo11n-pose.pt")),
    }

    return {
        "live": live_status,
        "summary": {
            "is_live_data": is_live,
            "status": live_status.get("status", "OFFLINE"),
            "status_message": live_status.get("status_message", "Camera Offline"),
            "total_vehicles": live_status["vehicle_count"] if is_live else None,
            "parked_vehicles": live_status["parked_vehicle_count"] if is_live else None,
            "moving_vehicles": live_status["moving_vehicle_count"] if is_live else None,
            "unique_session_vehicles": live_status["unique_vehicle_count"],
            "total_pedestrians": live_status["person_count"] if is_live else None,
            "active_proximity_events": live_status["active_proximity_count"] if is_live else 0,
            "todays_alerts": todays_alerts,
            "pending_review_alerts": pending_alerts,
            "total_alerts": total_alerts,
            "current_fps": live_status["fps"] if is_live else None,
            "inference_ms": live_status["inference_ms"] if is_live else None,
            "completed_video_jobs": completed_jobs,
            "total_sessions": total_sessions,
        },
        "behavioral": {
            "total_parked_vehicles": live_beh.get("total_parked_vehicles", live_status["parked_vehicle_count"] if is_live else None),
            "visible_persons": live_beh.get("visible_persons", live_status["person_count"] if is_live else None),
            "observed_associations": live_beh.get("observed_associations", 0 if is_live else None),
            "active_cross_vehicle_interactions": live_beh.get("active_cross_vehicle_interactions", 0 if is_live else 0),
            "possible_start_attempts": live_beh.get("possible_start_attempts", 0 if is_live else 0),
            "suspicious_interactions": live_beh.get("suspicious_interactions", 0 if is_live else 0),
            "high_priority_alerts": db.query(AlertRecord).filter(AlertRecord.severity.in_(["RED", "HIGH"])).count(),
            "events_pending_review": pending_alerts,
            "historical_parking_sessions": db.query(ParkingSessionRecord).count(),
            "historical_associations": db.query(PersonVehicleAssociationRecord).count(),
            "historical_interaction_events": db.query(InteractionEventRecord).count(),
            "human_reviews": db.query(HumanReviewRecord).count(),
            "pose_status": pose_status,
            "action_classifier_status": clf_status,
        },
        "recent_events": [
            {
                "id": a.id,
                "alert_uid": a.alert_uid,
                "created_at": a.created_at.isoformat() if a.created_at else None,
                "camera_id": a.camera_id,
                "person_track_id": a.person_track_id,
                "vehicle_track_id": a.vehicle_track_id,
                "vehicle_class": a.vehicle_class,
                "activity_type": a.activity_type,
                "severity": a.severity,
                "duration_sec": a.duration_sec,
                "spatial_method": a.spatial_method,
                "review_status": a.review_status,
                "snapshot_url": f"/{a.snapshot_path}" if a.snapshot_path else None,
            }
            for a in recent_rows
        ],
    }


@router.get("/analytics")
def get_analytics(
    time_range: str = Query(default="15m", alias="range"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return DB-backed time-series, class breakdowns, and hourly activity for Recharts."""
    since = _parse_range_start(time_range)
    perf_rows = (
        db.query(PerformanceMetricRecord)
        .filter(PerformanceMetricRecord.recorded_at >= since)
        .order_by(PerformanceMetricRecord.recorded_at.asc())
        .limit(300)
        .all()
    )
    alert_rows = (
        db.query(AlertRecord)
        .filter(AlertRecord.created_at >= since)
        .order_by(AlertRecord.created_at.asc())
        .all()
    )
    track_rows = (
        db.query(VehicleTrackRecord)
        .filter(VehicleTrackRecord.last_seen_at >= since)
        .all()
    )

    timeline: list[dict[str, Any]] = []
    for r in perf_rows:
        ts_str = r.recorded_at.strftime("%H:%M:%S") if r.recorded_at else ""
        timeline.append(
            {
                "timestamp": r.recorded_at.isoformat() if r.recorded_at else "",
                "label": ts_str,
                "vehicles": r.vehicle_count,
                "pedestrians": r.person_count,
                "parked": r.parked_vehicle_count,
                "moving": r.moving_vehicle_count,
                "fps": round(r.processing_fps or 0.0, 2),
                "capture_fps": round(r.capture_fps or 0.0, 2),
                "inference_ms": round(r.inference_ms or 0.0, 2),
                "end_to_end_ms": round(r.end_to_end_ms or 0.0, 2),
                "cpu_percent": round(r.cpu_percent or 0.0, 1),
                "ram_mb": round(r.ram_mb or 0.0, 1),
            }
        )

    # Vehicle class breakdown across historical tracks + current live state
    class_totals: dict[str, int] = {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
    for trk in track_rows:
        cls_k = (trk.vehicle_class or "").lower()
        if cls_k in class_totals:
            class_totals[cls_k] += 1

    # Alert frequency & hourly activity buckets
    alert_freq: dict[str, int] = defaultdict(int)
    for a in alert_rows:
        if a.created_at:
            bucket = a.created_at.strftime("%m-%d %H:00") if time_range == "7d" else a.created_at.strftime("%H:%M")
            alert_freq[bucket] += 1

    hourly_map: dict[int, dict[str, int]] = {
        h: {"hour": f"{h:02d}:00", "vehicles": 0, "pedestrians": 0, "samples": 0}
        for h in range(24)
    }
    for r in perf_rows:
        if r.recorded_at:
            hr = r.recorded_at.hour
            hourly_map[hr]["vehicles"] += int(r.vehicle_count or 0)
            hourly_map[hr]["pedestrians"] += int(r.person_count or 0)
            hourly_map[hr]["samples"] += 1

    hourly_activity = [
        {
            "hour": entry["hour"],
            "avg_vehicles": round(entry["vehicles"] / entry["samples"], 1) if entry["samples"] else 0,
            "avg_pedestrians": round(entry["pedestrians"] / entry["samples"], 1) if entry["samples"] else 0,
            "samples": entry["samples"],
        }
        for entry in hourly_map.values()
        if entry["samples"] > 0
    ]

    return {
        "range": time_range,
        "since": since.isoformat(),
        "sample_count": len(timeline),
        "timeline": timeline,
        "class_distribution": [
            {"class_name": k, "count": v} for k, v in class_totals.items()
        ],
        "alert_frequency": [
            {"bucket": k, "count": v} for k, v in sorted(alert_freq.items())
        ],
        "hourly_activity": hourly_activity,
    }
