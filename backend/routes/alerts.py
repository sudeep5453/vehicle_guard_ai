"""Alert history listing, filtering, review/dismissal, and CSV export endpoints."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.database import AlertRecord, HumanReviewRecord, ReviewHistoryRecord, commit_with_retry, get_db
from backend.schemas import AlertReviewRequest

router = APIRouter(prefix="/api", tags=["Alerts"])


def _serialize_alert(a: AlertRecord) -> dict[str, Any]:
    return {
        "id": a.id,
        "alert_uid": a.alert_uid,
        "session_id": a.session_id,
        "created_at": a.created_at.isoformat() if a.created_at else None,
        "video_timestamp_sec": a.video_timestamp_sec,
        "camera_id": a.camera_id,
        "person_track_id": a.person_track_id,
        "vehicle_track_id": a.vehicle_track_id,
        "vehicle_class": a.vehicle_class,
        "activity_type": a.activity_type,
        "severity": a.severity,
        "state": a.state,
        "duration_sec": a.duration_sec,
        "approach_count": a.approach_count,
        "confidence": a.confidence,
        "spatial_method": a.spatial_method,
        "review_status": a.review_status,
        "reviewer_notes": a.reviewer_notes,
        "snapshot_url": f"/{a.snapshot_path}" if a.snapshot_path else None,
        "clip_url": f"/{a.clip_path}" if a.clip_path else None,
        "previous_vehicle_id": a.previous_vehicle_id,
        "previous_vehicle_class": a.previous_vehicle_class,
        "target_vehicle_id": a.target_vehicle_id,
        "target_vehicle_class": a.target_vehicle_class,
        "risk_score": a.risk_score,
        "evidence_reliability": a.evidence_reliability,
        "risk_explanation": a.risk_explanation,
        "behavioral_sequence": json.loads(a.behavioral_sequence_json or "[]"),
        "feedback_category": a.feedback_category,
        "details": json.loads(a.details_json or "{}"),
    }


@router.get("/alerts/export")
def export_alerts_csv(
    review_status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    query = db.query(AlertRecord).order_by(AlertRecord.id.desc())
    if review_status:
        query = query.filter(AlertRecord.review_status == review_status)
    if severity:
        query = query.filter(AlertRecord.severity == severity)
    rows = query.all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "alert_uid",
            "created_at",
            "video_timestamp_sec",
            "camera_id",
            "person_track_id",
            "vehicle_track_id",
            "activity_type",
            "severity",
            "state",
            "duration_sec",
            "approach_count",
            "confidence",
            "spatial_method",
            "previous_vehicle_id",
            "target_vehicle_id",
            "risk_score",
            "review_status",
            "feedback_category",
            "reviewer_notes",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.alert_uid,
                r.created_at.isoformat() if r.created_at else "",
                r.video_timestamp_sec,
                r.camera_id,
                r.person_track_id,
                r.vehicle_track_id,
                r.activity_type,
                r.severity,
                r.state,
                r.duration_sec,
                r.approach_count,
                r.confidence,
                r.spatial_method,
                r.previous_vehicle_id or "",
                r.target_vehicle_id or "",
                r.risk_score if r.risk_score is not None else "",
                r.review_status,
                r.feedback_category or "",
                r.reviewer_notes,
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=vehicle_guard_alerts.csv"},
    )


@router.get("/alerts")
def list_alerts(
    search: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    spatial_method: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    query = db.query(AlertRecord)
    if review_status:
        query = query.filter(AlertRecord.review_status == review_status)
    if severity:
        query = query.filter(AlertRecord.severity == severity)
    if spatial_method:
        query = query.filter(AlertRecord.spatial_method == spatial_method)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            AlertRecord.activity_type.ilike(term)
            | AlertRecord.camera_id.ilike(term)
            | AlertRecord.alert_uid.ilike(term)
        )

    total = query.count()
    items = query.order_by(AlertRecord.id.desc()).offset(offset).limit(limit).all()
    return {
        "total": total,
        "alerts": [_serialize_alert(a) for a in items],
    }


@router.get("/alerts/{alert_id}")
def get_alert(alert_id: int, db: Session = Depends(get_db)) -> dict:
    alert = db.query(AlertRecord).filter(AlertRecord.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")
    return _serialize_alert(alert)


@router.patch("/alerts/{alert_id}")
def review_alert(
    alert_id: int, req: AlertReviewRequest, db: Session = Depends(get_db)
) -> dict:
    alert = db.query(AlertRecord).filter(AlertRecord.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")
    prev_status = alert.review_status or "PENDING_REVIEW"
    alert.review_status = req.review_status
    if req.feedback_category is not None:
        alert.feedback_category = req.feedback_category
    alert.reviewer_notes = req.reviewer_notes
    db.add(
        ReviewHistoryRecord(
            alert_id=alert.id,
            alert_uid=alert.alert_uid,
            previous_status=prev_status,
            new_status=req.review_status,
            reviewer_notes=req.reviewer_notes,
        )
    )
    db.add(
        HumanReviewRecord(
            alert_id=alert.id,
            alert_uid=alert.alert_uid,
            review_status=req.review_status,
            feedback_category=req.feedback_category,
            reviewer_notes=req.reviewer_notes,
        )
    )
    commit_with_retry(db)
    db.refresh(alert)
    return _serialize_alert(alert)


@router.get("/alerts/{alert_id}/history")
def get_alert_review_history(alert_id: int, db: Session = Depends(get_db)) -> dict:
    rows = (
        db.query(ReviewHistoryRecord)
        .filter(ReviewHistoryRecord.alert_id == alert_id)
        .order_by(ReviewHistoryRecord.id.desc())
        .all()
    )
    return {
        "history": [
            {
                "id": r.id,
                "alert_id": r.alert_id,
                "alert_uid": r.alert_uid,
                "previous_status": r.previous_status,
                "new_status": r.new_status,
                "reviewer_notes": r.reviewer_notes,
                "reviewed_at": r.reviewed_at.isoformat() if r.reviewed_at else None,
            }
            for r in rows
        ]
    }
