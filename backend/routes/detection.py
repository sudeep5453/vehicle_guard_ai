"""Live detection, camera discovery, vehicle tracking, browser cam & offline video endpoints."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from backend.config import config_manager
from backend.database import (
    BehavioralTimelineRecord,
    CameraRecord,
    DetectionEventRecord,
    DetectionSession,
    HumanReviewRecord,
    InteractionEventRecord,
    ParkingSessionRecord,
    PersonTrackRecord,
    PersonVehicleAssociationRecord,
    RiskAssessmentRecord,
    VehicleTrackRecord,
    VideoJob,
    commit_with_retry,
    get_db,
)
from backend.schemas import (
    BrowserFrameRequest,
    CameraCreateRequest,
    DetectionControlRequest,
    DetectionStartRequest,
)
from backend.services.detection_service import detection_service
from backend.utils.file_utils import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    ensure_within_directory,
    save_upload_streaming,
)
from computer_vision.action_recognition import TemporalActionClassifier
from computer_vision.video_processor import sanitize_source_url

router = APIRouter(prefix="/api", tags=["Detection, Cameras & Video"])


def _serialize_job(job: VideoJob) -> dict[str, Any]:
    summary = json.loads(job.summary_json or "{}")
    return {
        "id": job.id,
        "job_uid": job.job_uid,
        "session_id": job.session_id,
        "filename": job.filename,
        "status": job.status,
        "progress_pct": job.progress_pct,
        "spatial_mode": job.spatial_mode,
        "total_frames": job.total_frames,
        "processed_frames": job.processed_frames,
        "avg_fps": job.avg_fps,
        "alerts_count": job.alerts_count,
        "summary": summary,
        "error_message": job.error_message,
        "source_url": f"/{job.source_path}" if job.source_path else None,
        "processed_url": f"/{job.processed_path}" if job.processed_path else None,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


# ----------------------------------------------------------------------
# Cameras Management
# ----------------------------------------------------------------------


@router.get("/cameras")
def list_cameras(db: Session = Depends(get_db)) -> dict[str, Any]:
    discovered = detection_service.discover_cameras()
    saved_rows = db.query(CameraRecord).order_by(CameraRecord.id.asc()).all()
    saved = [
        {
            "camera_id": c.camera_id,
            "name": c.name,
            "source_type": c.source_type,
            "source_target": sanitize_source_url(c.source_target_masked),
            "status": c.status,
            "last_seen_at": c.last_seen_at.isoformat() if c.last_seen_at else None,
        }
        for c in saved_rows
    ]
    return {"discovered": discovered, "registered": saved}


@router.post("/cameras")
def register_camera(req: CameraCreateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    masked = sanitize_source_url(req.source_target)
    row = db.query(CameraRecord).filter(CameraRecord.camera_id == req.camera_id).first()
    if row is None:
        row = CameraRecord(
            camera_id=req.camera_id,
            name=req.name,
            source_type=req.source_type,
            source_target_masked=masked,
            status="OFFLINE",
        )
        db.add(row)
    else:
        row.name = req.name
        row.source_type = req.source_type
        row.source_target_masked = masked
    commit_with_retry(db)
    db.refresh(row)
    return {
        "camera_id": row.camera_id,
        "name": row.name,
        "source_type": row.source_type,
        "source_target": row.source_target_masked,
        "status": row.status,
    }


@router.get("/cameras/{camera_id}/status")
def get_camera_status(camera_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    live_st = detection_service.get_status()
    if live_st.get("camera_id") == camera_id and live_st.get("running"):
        return live_st
    row = db.query(CameraRecord).filter(CameraRecord.camera_id == camera_id).first()
    if not row:
        return {"camera_id": camera_id, "status": "OFFLINE", "running": False, "is_live_data": False}
    return {
        "camera_id": row.camera_id,
        "name": row.name,
        "source_type": row.source_type,
        "source_path": row.source_target_masked,
        "status": row.status,
        "running": False,
        "is_live_data": False,
        "last_seen_at": row.last_seen_at.isoformat() if row.last_seen_at else None,
    }


# ----------------------------------------------------------------------
# Live Detection Controls
# ----------------------------------------------------------------------


@router.post("/detection/start")
def start_detection(req: DetectionStartRequest) -> dict[str, Any]:
    try:
        status = detection_service.start_live(
            source_type=req.source_type,
            source_path=req.source_path,
            camera_id=req.camera_id,
            spatial_mode=req.spatial_mode,
            show_depth_overlay=req.show_depth_overlay,
            playback_speed=req.playback_speed,
            performance_profile=req.performance_profile,
            model_name=req.model_name,
            confidence_threshold=req.confidence_threshold,
            iou_threshold=req.iou_threshold,
            imgsz=req.imgsz,
            tracking_enabled=req.tracking_enabled,
            loop_video=req.loop_video,
            show_boxes=req.show_boxes,
            show_track_ids=req.show_track_ids,
            show_association_lines=req.show_association_lines,
            show_behavior_overlays=req.show_behavior_overlays,
            pose_enabled=req.pose_enabled,
        )
        return {"started": True, "status": status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_source_url(str(exc))) from exc


@router.post("/detection/stop")
def stop_detection() -> dict[str, Any]:
    status = detection_service.stop_live()
    return {"stopped": True, "status": status}


@router.post("/detection/pause")
def pause_detection() -> dict[str, Any]:
    status = detection_service.pause_live()
    return {"paused": True, "status": status}


@router.post("/detection/resume")
def resume_detection() -> dict[str, Any]:
    status = detection_service.resume_live()
    return {"resumed": True, "status": status}


@router.post("/detection/restart")
def restart_detection() -> dict[str, Any]:
    try:
        status = detection_service.restart_live()
        return {"restarted": True, "status": status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_source_url(str(exc))) from exc


@router.post("/detection/control")
def control_detection(req: DetectionControlRequest) -> dict[str, Any]:
    try:
        status = detection_service.control_live(
            action=req.action,
            playback_speed=req.playback_speed,
            spatial_mode=req.spatial_mode,
            show_depth_overlay=req.show_depth_overlay,
            show_boxes=req.show_boxes,
            show_track_ids=req.show_track_ids,
            show_association_lines=req.show_association_lines,
            show_behavior_overlays=req.show_behavior_overlays,
            pose_enabled=req.pose_enabled,
            confidence_threshold=req.confidence_threshold,
            iou_threshold=req.iou_threshold,
            imgsz=req.imgsz,
            tracking_enabled=req.tracking_enabled,
            active_model=req.active_model,
            performance_profile=req.performance_profile,
            frame_skip=req.frame_skip,
        )
        return {"status": status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/detection/browser-frame")
def push_browser_frame(req: BrowserFrameRequest) -> dict[str, Any]:
    try:
        return detection_service.ingest_browser_frame(
            frame_b64=req.frame_b64,
            camera_id=req.camera_id,
            session_id=req.session_id,
            timestamp_ms=req.timestamp_ms,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/detection/snapshot")
def capture_manual_snapshot() -> dict[str, Any]:
    try:
        return detection_service.save_manual_snapshot()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/detection/recording/start")
def start_live_recording() -> dict[str, Any]:
    try:
        return detection_service.start_recording()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/detection/recording/stop")
def stop_live_recording() -> dict[str, Any]:
    return detection_service.stop_recording()


@router.get("/detection/status")
def get_detection_status() -> dict[str, Any]:
    return detection_service.get_status()


@router.get("/detection/live")
def get_live_detection_snapshot() -> dict[str, Any]:
    return detection_service.get_live_detections_snapshot()


@router.get("/detection/history")
def get_detection_history(
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    total = db.query(DetectionSession).count()
    sessions = (
        db.query(DetectionSession)
        .order_by(DetectionSession.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    events = (
        db.query(DetectionEventRecord)
        .order_by(DetectionEventRecord.id.desc())
        .limit(50)
        .all()
    )
    return {
        "total_sessions": total,
        "sessions": [
            {
                "session_id": s.session_id,
                "camera_id": s.camera_id,
                "source_type": s.source_type,
                "source_masked": s.source_masked,
                "model_name": s.model_name,
                "spatial_mode": s.spatial_mode,
                "device": s.device,
                "status": s.status,
                "total_frames": s.total_frames,
                "unique_vehicles": s.unique_vehicles,
                "unique_persons": s.unique_persons,
                "total_alerts": s.total_alerts,
                "avg_fps": s.avg_fps,
                "avg_inference_ms": s.avg_inference_ms,
                "dropped_frames": s.dropped_frames,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "ended_at": s.ended_at.isoformat() if s.ended_at else None,
            }
            for s in sessions
        ],
        "recent_events": [
            {
                "event_uid": e.event_uid,
                "session_id": e.session_id,
                "camera_id": e.camera_id,
                "person_track_id": e.person_track_id,
                "vehicle_track_id": e.vehicle_track_id,
                "event_type": e.event_type,
                "state": e.state,
                "severity": e.severity,
                "proximity_duration_sec": e.proximity_duration_sec,
                "confidence": e.confidence,
                "spatial_method": e.spatial_method,
                "created_at": e.created_at.isoformat() if e.created_at else None,
                "resolved_at": e.resolved_at.isoformat() if e.resolved_at else None,
            }
            for e in events
        ],
    }


# ----------------------------------------------------------------------
# Vehicle Tracking & Statistics Endpoints
# ----------------------------------------------------------------------


@router.get("/vehicles/live")
def get_live_vehicles() -> dict[str, Any]:
    snap = detection_service.get_live_detections_snapshot()
    vehicles = [d for d in snap.get("detections", []) if d.get("is_vehicle")]
    persons = [d for d in snap.get("detections", []) if d.get("is_person")]
    return {
        "status": snap["status"],
        "is_live_data": snap["is_live_data"],
        "session_id": snap.get("session_id"),
        "camera_id": snap.get("camera_id"),
        "vehicle_count": snap["vehicle_count"],
        "parked_vehicle_count": snap["parked_vehicle_count"],
        "moving_vehicle_count": snap["moving_vehicle_count"],
        "unique_vehicle_count": snap["unique_vehicle_count"],
        "person_count": snap["person_count"],
        "class_counts": snap["class_counts"],
        "vehicles": vehicles,
        "persons": persons,
    }


@router.get("/vehicles/history")
def get_vehicle_history(
    session_id: str | None = Query(default=None),
    vehicle_class: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(VehicleTrackRecord)
    if session_id:
        query = query.filter(VehicleTrackRecord.session_id == session_id)
    if vehicle_class:
        query = query.filter(VehicleTrackRecord.vehicle_class == vehicle_class)
    total = query.count()
    rows = query.order_by(VehicleTrackRecord.id.desc()).offset(offset).limit(limit).all()
    return {
        "total": total,
        "tracks": [
            {
                "id": r.id,
                "session_id": r.session_id,
                "camera_id": r.camera_id,
                "track_id": r.track_id,
                "vehicle_class": r.vehicle_class,
                "confidence": r.confidence,
                "duration_sec": r.duration_sec,
                "movement_status": r.movement_status,
                "is_parked": r.is_parked,
                "first_seen_at": r.first_seen_at.isoformat() if r.first_seen_at else None,
                "last_seen_at": r.last_seen_at.isoformat() if r.last_seen_at else None,
            }
            for r in rows
        ],
    }


@router.get("/vehicles/statistics")
def get_vehicle_statistics(db: Session = Depends(get_db)) -> dict[str, Any]:
    snap = detection_service.get_status()
    rows = db.query(VehicleTrackRecord).all()
    by_class: dict[str, int] = {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
    parked_hist = 0
    for r in rows:
        k = (r.vehicle_class or "").lower()
        if k in by_class:
            by_class[k] += 1
        if r.is_parked:
            parked_hist += 1
    total_hist = len(rows)
    return {
        "live": {
            "is_live_data": snap["is_live_data"],
            "visible_vehicles": snap["vehicle_count"],
            "unique_session_vehicles": snap["unique_vehicle_count"],
            "parked_vehicles": snap["parked_vehicle_count"],
            "moving_vehicles": snap["moving_vehicle_count"],
            "visible_persons": snap["person_count"],
            "class_counts": snap["class_counts"],
        },
        "historical": {
            "total_tracked_vehicles": total_hist,
            "total_tracked_persons": db.query(PersonTrackRecord).count(),
            "parked_tracks": parked_hist,
            "moving_tracks": max(0, total_hist - parked_hist),
            "by_class": by_class,
        },
    }


# ----------------------------------------------------------------------
# Uploaded Video Processing & Downloads
# ----------------------------------------------------------------------


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    spatial_mode: str = Form("adaptive_perspective"),
    auto_process: bool = Form(True),
) -> dict[str, Any]:
    max_bytes = config_manager.max_upload_bytes
    saved_path, size_bytes = await save_upload_streaming(
        upload=file,
        dest_dir=config_manager.uploads_dir,
        max_bytes=max_bytes,
        allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
    )

    job_info: dict[str, Any] | None = None
    if auto_process:
        job_info = detection_service.enqueue_video_processing(
            source_path=saved_path,
            filename=saved_path.name,
            spatial_mode=spatial_mode,
        )

    return {
        "uploaded": True,
        "filename": saved_path.name,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "path": str(saved_path.relative_to(config_manager.root_dir)).replace("\\", "/"),
        "job": job_info,
    }


@router.get("/videos")
def list_videos(db: Session = Depends(get_db)) -> dict[str, Any]:
    jobs = db.query(VideoJob).order_by(VideoJob.id.desc()).limit(25).all()
    demo_dir = config_manager.datasets_dir / "demo"
    demo_files = []
    if demo_dir.exists():
        for p in sorted(demo_dir.glob("*.mp4")):
            demo_files.append(
                {
                    "name": p.name,
                    "path": str(p.relative_to(config_manager.root_dir)).replace("\\", "/"),
                    "url": f"/datasets/demo/{p.name}",
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
    return {
        "jobs": [_serialize_job(j) for j in jobs],
        "demo_videos": demo_files,
    }


@router.get("/videos/{job_uid}")
def get_video_job(job_uid: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    j = db.query(VideoJob).filter(VideoJob.job_uid == job_uid).first()
    if not j:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return _serialize_job(j)


@router.get("/video/{job_uid}/progress")
def get_video_progress(job_uid: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    j = db.query(VideoJob).filter(VideoJob.job_uid == job_uid).first()
    if not j:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return {
        "job_uid": j.job_uid,
        "status": j.status,
        "progress_pct": j.progress_pct,
        "processed_frames": j.processed_frames,
        "total_frames": j.total_frames,
        "avg_fps": j.avg_fps,
        "alerts_count": j.alerts_count,
        "error_message": j.error_message,
    }


@router.post("/video/{job_uid}/cancel")
def cancel_video_job(job_uid: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    j = db.query(VideoJob).filter(VideoJob.job_uid == job_uid).first()
    if not j:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return detection_service.cancel_video_job(job_uid)


@router.get("/video/{job_uid}/download")
def download_video_result(
    job_uid: str,
    format: str = Query(default="mp4"),
    db: Session = Depends(get_db),
):
    j = db.query(VideoJob).filter(VideoJob.job_uid == job_uid).first()
    if not j:
        raise HTTPException(status_code=404, detail="Video job not found.")

    if format.lower() == "csv":
        summary = json.loads(j.summary_json or "{}")
        timeline = summary.get("timeline", [])
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["timestamp_sec", "frame", "vehicles", "parked_vehicles", "persons", "fps", "alerts"])
        for row in timeline:
            writer.writerow(
                [
                    row.get("timestamp_sec", 0.0),
                    row.get("frame", 0),
                    row.get("vehicles", 0),
                    row.get("parked_vehicles", 0),
                    row.get("persons", 0),
                    row.get("fps", 0.0),
                    row.get("alerts", 0),
                ]
            )
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={j.job_uid}_results.csv"},
        )

    if not j.processed_path:
        raise HTTPException(status_code=400, detail="Processed video not generated yet.")
    target = ensure_within_directory(config_manager.root_dir / j.processed_path, config_manager.root_dir)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Processed video file is missing on disk.")
    return FileResponse(
        path=target,
        media_type="video/mp4",
        filename=f"{j.job_uid}_processed.mp4",
    )


# ----------------------------------------------------------------------
# Depth Frame Inspector
# ----------------------------------------------------------------------


@router.post("/depth/analyze")
async def analyze_depth_frame(
    file: UploadFile | None = File(default=None),
    video_path: str | None = Form(default=None),
    frame_index: int = Form(30),
    depth_diff_threshold: float | None = Form(default=None),
) -> dict[str, Any]:
    frame_bgr: np.ndarray | None = None

    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext in ALLOWED_IMAGE_EXTENSIONS:
            data = await file.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif ext in ALLOWED_VIDEO_EXTENSIONS:
            tmp_p, _ = await save_upload_streaming(
                upload=file,
                dest_dir=config_manager.uploads_dir,
                max_bytes=config_manager.max_upload_bytes,
                allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
            )
            cap = cv2.VideoCapture(str(tmp_p))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
            ok, img = cap.read()
            cap.release()
            tmp_p.unlink(missing_ok=True)
            if ok:
                frame_bgr = img
        else:
            raise HTTPException(status_code=400, detail="Upload an image or video file for depth analysis.")
    else:
        rel_target = video_path or "datasets/demo/parking_lot_demo.mp4"
        candidate = Path(rel_target)
        if not candidate.is_absolute():
            candidate = config_manager.root_dir / candidate
        ensure_within_directory(candidate, config_manager.root_dir)
        if not candidate.exists():
            demo_vids = sorted((config_manager.datasets_dir / "demo").glob("*.mp4"))
            if not demo_vids:
                raise HTTPException(status_code=404, detail="No demo video found for depth analysis.")
            candidate = demo_vids[0]
        cap = cv2.VideoCapture(str(candidate))
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, max(0, int(frame_index))))
        ok, img = cap.read()
        cap.release()
        if ok:
            frame_bgr = img

    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Unable to decode target frame for depth estimation.")

    return detection_service.analyze_single_frame_depth(
        frame_bgr=frame_bgr,
        depth_diff_threshold=depth_diff_threshold,
    )


# ----------------------------------------------------------------------
# Behavioral Security Monitoring Endpoints
# ----------------------------------------------------------------------


@router.get("/behavior/summary")
def get_behavior_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    snap = detection_service.get_live_detections_snapshot()
    live_beh = snap.get("behavioral_summary") or {}
    clf_status = snap.get("action_classifier_status") or TemporalActionClassifier().get_status()
    pose_status = snap.get("pose_status") or {
        "enabled": bool(config_manager.get_settings().get("pose_enabled", True)),
        "available": (config_manager.models_dir / "yolo11n-pose.pt").exists(),
        "model": str(config_manager.get_settings().get("pose_model", "models/yolo11n-pose.pt")),
    }
    return {
        "is_live_data": snap["is_live_data"],
        "status": snap["status"],
        "session_id": snap.get("session_id"),
        "live": live_beh,
        "associations": snap.get("associations", []),
        "behavioral_events": snap.get("behavioral_events", []),
        "parking_sessions": snap.get("parking_sessions", []),
        "pose_status": pose_status,
        "action_classifier_status": clf_status,
        "historical": {
            "total_parking_sessions": db.query(ParkingSessionRecord).count(),
            "total_associations": db.query(PersonVehicleAssociationRecord).count(),
            "total_interaction_events": db.query(InteractionEventRecord).count(),
            "high_priority_events": db.query(InteractionEventRecord)
            .filter(InteractionEventRecord.severity == "RED")
            .count(),
            "human_reviews": db.query(HumanReviewRecord).count(),
        },
    }


@router.get("/behavior/events")
def list_behavior_events(
    session_id: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(InteractionEventRecord)
    if session_id:
        query = query.filter(InteractionEventRecord.session_id == session_id)
    if severity:
        query = query.filter(InteractionEventRecord.severity == severity.upper())
    rows = query.order_by(InteractionEventRecord.id.desc()).limit(limit).all()

    events_out = []
    for r in rows:
        steps = (
            db.query(BehavioralTimelineRecord)
            .filter(BehavioralTimelineRecord.event_uid == r.event_uid)
            .order_by(BehavioralTimelineRecord.id.asc())
            .all()
        )
        ra = (
            db.query(RiskAssessmentRecord)
            .filter(RiskAssessmentRecord.event_uid == r.event_uid)
            .order_by(RiskAssessmentRecord.id.desc())
            .first()
        )
        events_out.append(
            {
                "event_uid": r.event_uid,
                "session_id": r.session_id,
                "camera_id": r.camera_id,
                "person_id": r.person_track_id,
                "previous_vehicle_id": r.previous_vehicle_id,
                "target_vehicle_id": r.target_vehicle_id,
                "target_vehicle_class": r.target_vehicle_class,
                "state": r.state,
                "severity": r.severity,
                "start_attempt_label": r.start_attempt_label,
                "interaction_duration_sec": r.interaction_duration_sec,
                "repeated_count": r.repeated_count,
                "pose_cues": json.loads(r.pose_cues_json or "[]"),
                "regions": json.loads(r.regions_json or "[]"),
                "confidence": r.confidence,
                "evidence_reliability": r.evidence_reliability,
                "heuristic_risk_score": r.heuristic_risk_score,
                "explanation": r.explanation,
                "suppression_reasons": json.loads(ra.suppression_reasons_json or "[]") if ra else [],
                "timeline": [
                    {
                        "time_iso": st.step_time_iso,
                        "video_timestamp_sec": st.video_timestamp_sec,
                        "stage": st.stage,
                        "description": st.description,
                        "severity": st.severity,
                    }
                    for st in steps
                ],
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
        )
    snap = detection_service.get_live_detections_snapshot()
    return {
        "events": events_out,
        "live_events": snap.get("behavioral_events", []),
    }


@router.get("/behavior/associations")
def list_behavior_associations(
    session_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    snap = detection_service.get_live_detections_snapshot()
    query = db.query(PersonVehicleAssociationRecord)
    if session_id:
        query = query.filter(PersonVehicleAssociationRecord.session_id == session_id)
    rows = query.order_by(PersonVehicleAssociationRecord.id.desc()).limit(limit).all()
    return {
        "live_associations": snap.get("associations", []),
        "historical_associations": [
            {
                "assoc_uid": r.assoc_uid,
                "session_id": r.session_id,
                "camera_id": r.camera_id,
                "person_id": r.person_track_id,
                "vehicle_id": r.vehicle_track_id,
                "vehicle_class": r.vehicle_class,
                "association_status": r.association_status,
                "confidence": r.association_confidence,
                "is_active": r.is_active,
                "evidence": json.loads(r.evidence_json or "{}"),
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ],
    }


@router.get("/behavior/timelines/{event_uid}")
def get_behavior_timeline(event_uid: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(BehavioralTimelineRecord)
        .filter(BehavioralTimelineRecord.event_uid == event_uid)
        .order_by(BehavioralTimelineRecord.id.asc())
        .all()
    )
    return {
        "event_uid": event_uid,
        "steps": [
            {
                "id": st.id,
                "person_id": st.person_track_id,
                "vehicle_id": st.vehicle_track_id,
                "time_iso": st.step_time_iso,
                "video_timestamp_sec": st.video_timestamp_sec,
                "stage": st.stage,
                "description": st.description,
                "severity": st.severity,
            }
            for st in rows
        ],
    }


@router.get("/behavior/zones")
def get_parking_zones() -> dict[str, Any]:
    s = config_manager.get_settings()
    return {"parking_zones": list(s.get("parking_zones", []) or [])}


@router.post("/behavior/zones")
def save_parking_zones(payload: dict[str, Any]) -> dict[str, Any]:
    zones = payload.get("parking_zones", [])
    if not isinstance(zones, list):
        raise HTTPException(status_code=400, detail="parking_zones must be a list of {name, polygon} items.")
    updated = config_manager.update_settings({"parking_zones": zones})
    detection_service.apply_settings(updated)
    return {"saved": True, "parking_zones": updated.get("parking_zones", [])}
