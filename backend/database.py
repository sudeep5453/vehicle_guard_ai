"""SQLite + SQLAlchemy database setup, normalized tables, safe migrations, and retention helpers."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from backend.config import config_manager

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _build_engine():
    db_url = config_manager.database_url
    is_sqlite = db_url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 15.0} if is_sqlite else {}
    eng = create_engine(db_url, connect_args=connect_args, future=True)

    if is_sqlite:
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.execute("PRAGMA busy_timeout=15000;")
                cursor.execute("PRAGMA foreign_keys=ON;")
            finally:
                cursor.close()

    return eng


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


# ---------------------------------------------------------------------------
# Core Preserved Tables (with additive non-breaking extensions)
# ---------------------------------------------------------------------------


class AlertRecord(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    alert_uid = Column(String(64), unique=True, index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)
    video_timestamp_sec = Column(Float, default=0.0)
    camera_id = Column(String(64), index=True, default="cam-01")
    person_track_id = Column(Integer, nullable=False)
    vehicle_track_id = Column(Integer, nullable=False)
    vehicle_class = Column(String(32), nullable=True)
    activity_type = Column(String(128), nullable=False)
    severity = Column(String(32), index=True, default="MEDIUM")
    state = Column(String(32), default="ALERT")
    duration_sec = Column(Float, default=0.0)
    approach_count = Column(Integer, default=1)
    confidence = Column(Float, default=0.0)
    spatial_method = Column(String(64), default="adaptive_perspective")
    review_status = Column(String(32), index=True, default="PENDING_REVIEW")
    reviewer_notes = Column(Text, default="")
    snapshot_path = Column(String(512), nullable=True)
    clip_path = Column(String(512), nullable=True)
    details_json = Column(Text, default="{}")
    previous_vehicle_id = Column(Integer, nullable=True)
    previous_vehicle_class = Column(String(32), nullable=True)
    target_vehicle_id = Column(Integer, nullable=True)
    target_vehicle_class = Column(String(32), nullable=True)
    risk_score = Column(Float, default=0.0)
    evidence_reliability = Column(String(16), default="MEDIUM")
    risk_explanation = Column(Text, default="")
    behavioral_sequence_json = Column(Text, default="[]")
    feedback_category = Column(String(64), nullable=True)


class VideoJob(Base):
    __tablename__ = "video_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_uid = Column(String(64), unique=True, index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=True)
    filename = Column(String(256), nullable=False)
    source_path = Column(String(512), nullable=False)
    processed_path = Column(String(512), nullable=True)
    status = Column(String(32), index=True, default="QUEUED")
    progress_pct = Column(Float, default=0.0)
    spatial_mode = Column(String(64), default="adaptive_perspective")
    total_frames = Column(Integer, default=0)
    processed_frames = Column(Integer, default=0)
    avg_fps = Column(Float, default=0.0)
    alerts_count = Column(Integer, default=0)
    summary_json = Column(Text, default="{}")
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)


class DatasetAnnotationItem(Base):
    __tablename__ = "dataset_annotations"

    id = Column(Integer, primary_key=True, index=True)
    sample_uid = Column(String(128), unique=True, index=True, nullable=False)
    dataset_source = Column(String(64), index=True, nullable=False)
    split = Column(String(32), index=True, default="train")
    image_path = Column(String(512), nullable=False)
    label_path = Column(String(512), nullable=True)
    event_label = Column(String(64), index=True, default="Unknown activity")
    annotation_origin = Column(String(64), index=True, default="pseudo_label")
    object_count = Column(Integer, default=0)
    review_status = Column(String(32), index=True, default="PENDING")
    reviewer_notes = Column(Text, default="")
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_uid = Column(String(64), unique=True, index=True, nullable=False)
    base_model = Column(String(128), nullable=False)
    epochs = Column(Integer, default=50)
    imgsz = Column(Integer, default=640)
    batch_size = Column(Integer, default=8)
    optimizer = Column(String(32), default="AdamW")
    status = Column(String(32), index=True, default="QUEUED")
    current_epoch = Column(Integer, default=0)
    metrics_json = Column(Text, default="{}")
    history_json = Column(Text, default="[]")
    checkpoint_path = Column(String(512), nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), default=utc_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)


# ---------------------------------------------------------------------------
# Phase 8 Normalized Monitoring, Tracking & Telemetry Tables
# ---------------------------------------------------------------------------


class CameraRecord(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(128), nullable=False)
    source_type = Column(String(32), default="webcam")  # webcam | browser_webcam | rtsp | local | demo
    source_target_masked = Column(String(512), default="")
    is_active = Column(Boolean, default=True)
    status = Column(String(32), default="OFFLINE")
    last_seen_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class DetectionSession(Base):
    __tablename__ = "detection_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), unique=True, index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    source_type = Column(String(32), nullable=False)
    source_masked = Column(String(512), default="")
    model_name = Column(String(128), default="models/yolo11n.pt")
    spatial_mode = Column(String(64), default="adaptive_perspective")
    device = Column(String(32), default="cpu")
    status = Column(String(32), index=True, default="CONNECTING")
    total_frames = Column(Integer, default=0)
    unique_vehicles = Column(Integer, default=0)
    unique_persons = Column(Integer, default=0)
    total_alerts = Column(Integer, default=0)
    avg_fps = Column(Float, default=0.0)
    avg_inference_ms = Column(Float, default=0.0)
    dropped_frames = Column(Integer, default=0)
    started_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class VehicleTrackRecord(Base):
    __tablename__ = "vehicle_tracks"
    __table_args__ = (
        Index("ix_vehicle_tracks_session_track", "session_id", "track_id", unique=True),
    )

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    track_id = Column(Integer, index=True, nullable=False)
    vehicle_class = Column(String(32), index=True, nullable=False)
    confidence = Column(Float, default=0.0)
    first_seen_at = Column(DateTime(timezone=True), default=utc_now)
    last_seen_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    duration_sec = Column(Float, default=0.0)
    movement_status = Column(String(32), index=True, default="stationary")
    is_parked = Column(Boolean, default=False)
    bbox_json = Column(Text, default="[]")
    created_at = Column(DateTime(timezone=True), default=utc_now)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class PersonTrackRecord(Base):
    __tablename__ = "person_tracks"
    __table_args__ = (
        Index("ix_person_tracks_session_track", "session_id", "track_id", unique=True),
    )

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    track_id = Column(Integer, index=True, nullable=False)
    confidence = Column(Float, default=0.0)
    first_seen_at = Column(DateTime(timezone=True), default=utc_now)
    last_seen_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    duration_sec = Column(Float, default=0.0)
    bbox_json = Column(Text, default="[]")
    created_at = Column(DateTime(timezone=True), default=utc_now)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class DetectionEventRecord(Base):
    __tablename__ = "detection_events"
    __table_args__ = (
        Index("ix_detection_events_session_created", "session_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    event_uid = Column(String(64), unique=True, index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=True)
    camera_id = Column(String(64), index=True, default="cam-01")
    person_track_id = Column(Integer, nullable=False)
    vehicle_track_id = Column(Integer, nullable=False)
    event_type = Column(String(128), nullable=False)
    state = Column(String(32), index=True, default="NORMAL")
    severity = Column(String(32), default="LOW")
    proximity_duration_sec = Column(Float, default=0.0)
    confidence = Column(Float, default=0.0)
    spatial_method = Column(String(64), default="adaptive_perspective")
    details_json = Column(Text, default="{}")
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class PerformanceMetricRecord(Base):
    __tablename__ = "performance_metrics"
    __table_args__ = (
        Index("ix_performance_metrics_session_ts", "session_id", "recorded_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    capture_fps = Column(Float, default=0.0)
    processing_fps = Column(Float, default=0.0)
    display_fps = Column(Float, default=0.0)
    inference_ms = Column(Float, default=0.0)
    end_to_end_ms = Column(Float, default=0.0)
    depth_ms = Column(Float, default=0.0)
    dropped_frames = Column(Integer, default=0)
    vehicle_count = Column(Integer, default=0)
    person_count = Column(Integer, default=0)
    parked_vehicle_count = Column(Integer, default=0)
    moving_vehicle_count = Column(Integer, default=0)
    class_counts_json = Column(Text, default="{}")
    cpu_percent = Column(Float, default=0.0)
    ram_mb = Column(Float, default=0.0)
    gpu_percent = Column(Float, nullable=True)
    recorded_at = Column(DateTime(timezone=True), default=utc_now, index=True)


class SystemSettingRecord(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String(128), unique=True, index=True, nullable=False)
    value_json = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class ReviewHistoryRecord(Base):
    __tablename__ = "review_history"

    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(Integer, index=True, nullable=False)
    alert_uid = Column(String(64), index=True, nullable=False)
    previous_status = Column(String(32), nullable=False)
    new_status = Column(String(32), nullable=False)
    reviewer_notes = Column(Text, default="")
    reviewed_at = Column(DateTime(timezone=True), default=utc_now, index=True)


# ---------------------------------------------------------------------------
# Behavioral Theft / Cross-Vehicle / Pose / Risk / Review Tables
# ---------------------------------------------------------------------------


class ParkingSessionRecord(Base):
    __tablename__ = "parking_sessions"
    __table_args__ = (
        Index("ix_parking_sessions_sess_veh", "detection_session_id", "vehicle_track_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    session_uid = Column(String(64), unique=True, index=True, nullable=False)
    detection_session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    vehicle_track_id = Column(Integer, index=True, nullable=False)
    vehicle_class = Column(String(32), nullable=False)
    state = Column(String(32), index=True, default="ENTERING")
    zone_name = Column(String(64), default="default")
    entered_at = Column(DateTime(timezone=True), default=utc_now)
    parked_at = Column(DateTime(timezone=True), nullable=True)
    departed_at = Column(DateTime(timezone=True), nullable=True)
    lost_at = Column(DateTime(timezone=True), nullable=True)
    parked_duration_sec = Column(Float, default=0.0)
    was_occupied = Column(Boolean, default=False)
    had_interaction = Column(Boolean, default=False)
    bbox_json = Column(Text, default="[]")
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class PersonVehicleAssociationRecord(Base):
    __tablename__ = "person_vehicle_associations"
    __table_args__ = (
        Index("ix_pva_sess_pair", "session_id", "person_track_id", "vehicle_track_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    assoc_uid = Column(String(64), unique=True, index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    person_track_id = Column(Integer, index=True, nullable=False)
    vehicle_track_id = Column(Integer, index=True, nullable=False)
    vehicle_class = Column(String(32), nullable=False)
    association_status = Column(String(32), index=True, default="OBSERVED_ARRIVAL")
    association_confidence = Column(Float, default=0.0)
    arrival_ts = Column(DateTime(timezone=True), default=utc_now)
    parking_ts = Column(DateTime(timezone=True), nullable=True)
    last_interaction_ts = Column(DateTime(timezone=True), default=utc_now)
    expiration_ts = Column(DateTime(timezone=True), nullable=True)
    evidence_json = Column(Text, default="{}")
    is_active = Column(Boolean, default=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class InteractionEventRecord(Base):
    __tablename__ = "interaction_events"
    __table_args__ = (
        Index("ix_interaction_events_sess_created", "session_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    event_uid = Column(String(64), unique=True, index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    person_track_id = Column(Integer, index=True, nullable=False)
    previous_vehicle_id = Column(Integer, nullable=True)
    target_vehicle_id = Column(Integer, index=True, nullable=False)
    target_vehicle_class = Column(String(32), default="vehicle")
    state = Column(String(48), index=True, default="NORMAL")
    severity = Column(String(16), index=True, default="GREEN")
    start_attempt_label = Column(String(128), nullable=True)
    interaction_duration_sec = Column(Float, default=0.0)
    repeated_count = Column(Integer, default=0)
    pose_cues_json = Column(Text, default="[]")
    regions_json = Column(Text, default="[]")
    confidence = Column(Float, default=0.0)
    evidence_reliability = Column(String(16), default="MEDIUM")
    heuristic_risk_score = Column(Float, default=0.0)
    explanation = Column(Text, default="")
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class BehavioralTimelineRecord(Base):
    __tablename__ = "behavioral_timelines"

    id = Column(Integer, primary_key=True, index=True)
    event_uid = Column(String(64), index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=False)
    camera_id = Column(String(64), index=True, default="cam-01")
    person_track_id = Column(Integer, nullable=False)
    vehicle_track_id = Column(Integer, nullable=True)
    step_time_iso = Column(String(64), nullable=False)
    video_timestamp_sec = Column(Float, default=0.0)
    stage = Column(String(64), nullable=False)
    description = Column(Text, nullable=False)
    severity = Column(String(16), default="GREEN")
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)


class RiskAssessmentRecord(Base):
    __tablename__ = "risk_assessments"

    id = Column(Integer, primary_key=True, index=True)
    assessment_uid = Column(String(64), unique=True, index=True, nullable=False)
    event_uid = Column(String(64), index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=False)
    person_track_id = Column(Integer, nullable=False)
    previous_vehicle_id = Column(Integer, nullable=True)
    target_vehicle_id = Column(Integer, nullable=False)
    heuristic_risk_score = Column(Float, default=0.0)
    severity = Column(String(16), index=True, default="GREEN")
    evidence_reliability = Column(String(16), default="MEDIUM")
    factors_json = Column(Text, default="[]")
    suppression_reasons_json = Column(Text, default="[]")
    explanation = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)


class AlertEvidenceRecord(Base):
    __tablename__ = "alert_evidence"

    id = Column(Integer, primary_key=True, index=True)
    alert_uid = Column(String(64), index=True, nullable=False)
    evidence_type = Column(String(16), nullable=False)  # snapshot | clip
    file_path = Column(String(512), nullable=False)
    pre_event_sec = Column(Float, default=10.0)
    post_event_sec = Column(Float, default=10.0)
    duration_sec = Column(Float, default=0.0)
    ready = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, index=True)


class HumanReviewRecord(Base):
    __tablename__ = "human_reviews"

    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(Integer, index=True, nullable=True)
    alert_uid = Column(String(64), index=True, nullable=True)
    interaction_event_uid = Column(String(64), index=True, nullable=True)
    review_status = Column(String(32), index=True, nullable=False)
    feedback_category = Column(String(64), index=True, nullable=True)
    reviewer_notes = Column(Text, default="")
    reviewed_at = Column(DateTime(timezone=True), default=utc_now, index=True)


# ---------------------------------------------------------------------------
# Idempotent Additive Schema Migration & Helper Operations
# ---------------------------------------------------------------------------


_ADDITIVE_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "alerts": [
        ("session_id", "VARCHAR(64)"),
        ("vehicle_class", "VARCHAR(32)"),
        ("updated_at", "DATETIME"),
        ("previous_vehicle_id", "INTEGER"),
        ("previous_vehicle_class", "VARCHAR(32)"),
        ("target_vehicle_id", "INTEGER"),
        ("target_vehicle_class", "VARCHAR(32)"),
        ("risk_score", "FLOAT"),
        ("evidence_reliability", "VARCHAR(16)"),
        ("risk_explanation", "TEXT"),
        ("behavioral_sequence_json", "TEXT"),
        ("feedback_category", "VARCHAR(64)"),
    ],
    "video_jobs": [
        ("session_id", "VARCHAR(64)"),
    ],
}

_EXTRA_INDEXES: list[str] = [
    "CREATE INDEX IF NOT EXISTS ix_alerts_session_id ON alerts (session_id)",
    "CREATE INDEX IF NOT EXISTS ix_video_jobs_session_id ON video_jobs (session_id)",
]


def _run_safe_migrations() -> None:
    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())
    with engine.begin() as conn:
        for table_name, cols in _ADDITIVE_COLUMNS.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {c["name"] for c in insp.get_columns(table_name)}
            for col_name, col_type in cols:
                if col_name not in existing_cols:
                    logger.info("Migrating DB: adding %s.%s (%s)", table_name, col_name, col_type)
                    conn.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")
                    )
        for idx_sql in _EXTRA_INDEXES:
            conn.execute(text(idx_sql))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    _run_safe_migrations()


def commit_with_retry(db: Session, retries: int = 3, delay_sec: float = 0.08) -> None:
    """Commit SQLAlchemy transaction with bounded retry for transient SQLite locks."""
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            db.commit()
            return
        except OperationalError as exc:
            last_exc = exc
            db.rollback()
            if "locked" in str(exc).lower() and attempt < retries - 1:
                time.sleep(delay_sec * (attempt + 1))
                continue
            raise
    if last_exc is not None:
        raise last_exc


def purge_expired_records(retention_days: int = 30, evidence_dir: str | Path = "evidence") -> dict[str, int]:
    """Enforce evidence/metric retention limits without touching unreviewed pending alerts."""
    days = max(1, int(retention_days))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    removed_metrics = 0
    removed_files = 0
    db = SessionLocal()
    try:
        removed_metrics = (
            db.query(PerformanceMetricRecord)
            .filter(PerformanceMetricRecord.recorded_at < cutoff)
            .delete(synchronize_session=False)
        )
        old_dismissed = (
            db.query(AlertRecord)
            .filter(
                AlertRecord.created_at < cutoff,
                AlertRecord.review_status == "DISMISSED_FALSE_ALARM",
            )
            .all()
        )
        for row in old_dismissed:
            for rel in (row.snapshot_path, row.clip_path):
                if rel:
                    p = Path(rel)
                    if not p.is_absolute():
                        p = config_manager.root_dir / rel
                    if p.exists() and p.is_file():
                        try:
                            p.unlink()
                            removed_files += 1
                        except OSError:
                            pass
            row.snapshot_path = None
            row.clip_path = None
        commit_with_retry(db)
    except Exception as exc:
        db.rollback()
        logger.warning("Retention cleanup skipped: %s", exc)
    finally:
        db.close()

    # Prune orphaned files older than retention_days in evidence subdirs
    ev_root = Path(evidence_dir)
    cutoff_ts = cutoff.timestamp()
    for sub in ("snapshots", "clips"):
        sub_dir = ev_root / sub
        if sub_dir.exists():
            for fp in sub_dir.iterdir():
                if fp.is_file() and fp.stat().st_mtime < cutoff_ts:
                    try:
                        fp.unlink()
                        removed_files += 1
                    except OSError:
                        pass

    return {"removed_metrics": removed_metrics, "removed_files": removed_files}


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
