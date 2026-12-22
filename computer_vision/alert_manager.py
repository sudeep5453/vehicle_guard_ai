"""Real-time alert management, compressed pre/post-event clip buffering, evidence & optional SMTP."""

from __future__ import annotations

import logging
import os
import smtplib
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from computer_vision.types import ActivityState, ActivityStatus, CrossVehicleState, SeverityLevel
from computer_vision.video_processor import write_video_clip

logger = logging.getLogger(__name__)


def _encode_ring_jpeg(frame_bgr: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return bytes(buf) if ok else b""


def _decode_ring_frames(encoded_list: list[bytes]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for raw in encoded_list:
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


class AlertManager:
    """Handles immediate alert notifications, JPEG-compressed 10s pre/post clip ring buffers, & SMTP."""

    def __init__(
        self,
        evidence_dir: str | Path = "evidence",
        clip_buffer_frames: int = 150,
        post_event_frames: int = 150,
        clip_fps: float = 15.0,
        pre_event_sec: float = 10.0,
        post_event_sec: float = 10.0,
        save_snapshots: bool = True,
        save_clips: bool = True,
        on_alert_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.evidence_dir = Path(evidence_dir)
        self.snapshots_dir = self.evidence_dir / "snapshots"
        self.clips_dir = self.evidence_dir / "clips"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)

        self.clip_fps = max(5.0, float(clip_fps))
        self.pre_event_sec = max(1.0, float(pre_event_sec))
        self.post_event_sec = max(0.0, float(post_event_sec))
        buf_max = max(15, int(clip_buffer_frames))
        self.clip_buffer: deque[bytes] = deque(maxlen=buf_max)
        self.post_event_frames = max(0, int(post_event_frames))
        self._pending_clips: list[dict[str, Any]] = []
        self._writer_threads: list[threading.Thread] = []
        self._recent_alert_pairs: dict[tuple[int, int], float] = {}
        self.save_snapshots = bool(save_snapshots)
        self.save_clips = bool(save_clips)
        self.on_alert_callback = on_alert_callback

    def configure_clip_window(self, pre_event_sec: float | None = None, post_event_sec: float | None = None) -> None:
        if pre_event_sec is not None:
            self.pre_event_sec = max(1.0, float(pre_event_sec))
            new_len = max(15, min(300, int(self.pre_event_sec * self.clip_fps)))
            if new_len != self.clip_buffer.maxlen:
                self.clip_buffer = deque(list(self.clip_buffer)[-new_len:], maxlen=new_len)
        if post_event_sec is not None:
            self.post_event_sec = max(0.0, float(post_event_sec))
            self.post_event_frames = max(0, min(300, int(self.post_event_sec * self.clip_fps)))

    def push_frame(self, annotated_frame: np.ndarray) -> None:
        jpeg = _encode_ring_jpeg(annotated_frame)
        if not jpeg:
            return
        self.clip_buffer.append(jpeg)
        if not self._pending_clips:
            return
        completed: list[dict[str, Any]] = []
        still_pending: list[dict[str, Any]] = []
        for task in self._pending_clips:
            task["frames"].append(jpeg)
            task["remaining"] -= 1
            if task["remaining"] <= 0:
                completed.append(task)
            else:
                still_pending.append(task)
        self._pending_clips = still_pending
        for task in completed:
            self._spawn_clip_write(task["frames"], task["clip_path"])

    def _spawn_clip_write(self, jpeg_frames: list[bytes], clip_path: Path) -> None:
        def _run() -> None:
            try:
                decoded = _decode_ring_frames(jpeg_frames)
                if len(decoded) >= 5:
                    write_video_clip(decoded, clip_path, fps=self.clip_fps)
            except Exception as exc:
                logger.warning("Clip finalize failed (%s): %s", clip_path, exc)

        t = threading.Thread(target=_run, daemon=True, name="vg-clip-writer")
        t.start()
        self._writer_threads = [th for th in self._writer_threads if th.is_alive()] + [t]

    def flush_pending_clips(self) -> None:
        for task in self._pending_clips:
            try:
                decoded = _decode_ring_frames(task["frames"])
                if len(decoded) >= 5:
                    write_video_clip(decoded, task["clip_path"], fps=self.clip_fps)
            except Exception as exc:
                logger.warning("Pending clip flush failed: %s", exc)
        self._pending_clips.clear()
        for t in self._writer_threads:
            if t.is_alive():
                t.join(timeout=3.0)
        self._writer_threads.clear()

    def reset_buffer(self) -> None:
        self.flush_pending_clips()
        self.clip_buffer.clear()
        self._recent_alert_pairs.clear()

    def _determine_severity(self, status: ActivityStatus) -> str:
        if status.duration_sec >= 20.0 or status.approach_count >= 3:
            return "HIGH"
        if status.state in (ActivityState.INTERACTION_REVIEW, ActivityState.ALERT):
            return "MEDIUM" if status.duration_sec < 18.0 else "HIGH"
        if status.state == ActivityState.LOITERING:
            return "MEDIUM"
        return "LOW"

    def _send_smtp_email_if_enabled(self, alert_data: dict[str, Any]) -> None:
        if os.getenv("SMTP_ENABLED", "false").strip().lower() not in ("1", "true", "yes"):
            return

        host = os.getenv("SMTP_HOST", "").strip()
        port = int(os.getenv("SMTP_PORT", "587"))
        use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() in ("1", "true", "yes")
        username = os.getenv("SMTP_USERNAME", "").strip()
        password = os.getenv("SMTP_PASSWORD", "").strip()
        from_email = os.getenv("SMTP_FROM_EMAIL", username).strip()
        to_emails = [
            e.strip() for e in os.getenv("SMTP_TO_EMAILS", "").split(",") if e.strip()
        ]

        if not host or not from_email or not to_emails:
            logger.warning("SMTP_ENABLED=true but SMTP configuration is incomplete; skipping email.")
            return

        msg = EmailMessage()
        msg["Subject"] = (
            f"[VEHICLE GUARD AI] {alert_data['severity']} Alert: {alert_data['activity_type']}"
        )
        msg["From"] = from_email
        msg["To"] = ", ".join(to_emails)
        msg.set_content(
            "Vehicle Guard AI Alert Notification\n"
            "Note: Alerts indicate behavioral events requiring human review, not proof of crime.\n\n"
            f"Camera: {alert_data['camera_id']}\n"
            f"Timestamp: {alert_data['created_at']}\n"
            f"Alert Type: {alert_data['activity_type']}\n"
            f"Person ID: P{alert_data['person_track_id']:03d}\n"
            f"Previous Vehicle ID: {alert_data.get('previous_vehicle_id')}\n"
            f"Target Vehicle ID: V{alert_data['vehicle_track_id']:03d}\n"
            f"Duration: {alert_data['duration_sec']:.1f}s\n"
            f"Severity: {alert_data['severity']}\n"
            f"Explanation: {alert_data.get('risk_explanation', '')}\n"
        )

        try:
            with smtplib.SMTP(host, port, timeout=10) as server:
                if use_tls:
                    server.starttls()
                if username and password:
                    server.login(username, password)
                server.send_message(msg)
            logger.info("Sent SMTP alert email for alert %s", alert_data["alert_uid"])
        except Exception as exc:
            logger.warning("Failed to send SMTP alert email: %s", exc)

    def _capture_evidence(
        self,
        alert_uid: str,
        annotated_frame: np.ndarray,
    ) -> tuple[str | None, str | None]:
        snapshot_rel: str | None = None
        clip_rel: str | None = None

        if self.save_snapshots:
            snap_path = self.snapshots_dir / f"{alert_uid}.jpg"
            cv2.imwrite(str(snap_path), annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            snapshot_rel = f"evidence/snapshots/{alert_uid}.jpg"

        if self.save_clips and len(self.clip_buffer) >= 5:
            clip_path = self.clips_dir / f"{alert_uid}.mp4"
            pre_frames = list(self.clip_buffer)
            decoded = _decode_ring_frames(pre_frames)
            ok = write_video_clip(decoded, clip_path, fps=self.clip_fps)
            if ok:
                clip_rel = f"evidence/clips/{alert_uid}.mp4"
                if self.post_event_frames > 0:
                    self._pending_clips.append(
                        {
                            "clip_path": clip_path,
                            "frames": pre_frames,
                            "remaining": self.post_event_frames,
                        }
                    )

        return snapshot_rel, clip_rel

    def handle_behavioral_events(
        self,
        events: list[Any],
        annotated_frame: np.ndarray,
        camera_id: str = "cam-01",
        video_timestamp_sec: float = 0.0,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Emit rich cross-vehicle/pose behavioral alerts immediately without blocking on post-event clips."""
        generated: list[dict[str, Any]] = []
        self.push_frame(annotated_frame)

        for ev in events:
            if not getattr(ev, "alert_triggered", False):
                continue

            pair = (int(ev.person_id), int(ev.target_vehicle_id))
            self._recent_alert_pairs[pair] = video_timestamp_sec

            alert_uid = f"alert_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            snapshot_rel, clip_rel = self._capture_evidence(alert_uid, annotated_frame)

            sev_map = {
                SeverityLevel.RED: "HIGH",
                SeverityLevel.ORANGE: "MEDIUM",
                SeverityLevel.YELLOW: "LOW",
                SeverityLevel.GREEN: "LOW",
            }
            sev_str = sev_map.get(ev.severity, "MEDIUM")
            alert_title = (
                "Suspicious Cross-Vehicle Interaction"
                if ev.is_cross_vehicle
                else ev.start_attempt_label or "Suspicious Vehicle Interaction"
            )

            alert_record: dict[str, Any] = {
                "alert_uid": alert_uid,
                "event_uid": ev.event_uid,
                "session_id": session_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "video_timestamp_sec": round(video_timestamp_sec, 2),
                "camera_id": camera_id,
                "person_track_id": ev.person_id,
                "vehicle_track_id": ev.target_vehicle_id,
                "vehicle_class": ev.target_vehicle_class,
                "previous_vehicle_id": ev.previous_vehicle_id,
                "previous_vehicle_class": ev.previous_vehicle_class,
                "target_vehicle_id": ev.target_vehicle_id,
                "target_vehicle_class": ev.target_vehicle_class,
                "activity_type": alert_title,
                "observed_activity": f"{ev.start_attempt_label}: {ev.explanation}",
                "severity": sev_str,
                "severity_color": ev.severity.value,
                "state": ev.state.value,
                "duration_sec": round(ev.interaction_duration_sec, 2),
                "approach_count": ev.repeated_count,
                "confidence": round(min(1.0, max(0.3, ev.heuristic_risk_score / 100.0)), 3),
                "heuristic_risk_score": round(ev.heuristic_risk_score, 1),
                "evidence_reliability": ev.evidence_reliability,
                "risk_explanation": ev.explanation,
                "behavioral_sequence": list(ev.timeline),
                "spatial_method": "behavioral_pose_spatial",
                "review_status": "PENDING_REVIEW",
                "snapshot_path": snapshot_rel,
                "clip_path": clip_rel,
                "pre_event_sec": self.pre_event_sec,
                "post_event_sec": self.post_event_sec,
                "details": {
                    "regions_contacted": ev.regions_contacted,
                    "pose_cues": ev.pose_cues,
                    "is_cross_vehicle": ev.is_cross_vehicle,
                    "previous_vehicle_id": ev.previous_vehicle_id,
                    "previous_vehicle_class": ev.previous_vehicle_class,
                    "target_vehicle_id": ev.target_vehicle_id,
                    "target_vehicle_class": ev.target_vehicle_class,
                    "behavioral_sequence": list(ev.timeline),
                },
            }

            if self.on_alert_callback is not None:
                try:
                    self.on_alert_callback(alert_record)
                except Exception as exc:
                    logger.error("Alert persistence callback failed: %s", exc)

            self._send_smtp_email_if_enabled(alert_record)
            generated.append(alert_record)

        return generated

    def handle_activities(
        self,
        statuses: list[ActivityStatus],
        annotated_frame: np.ndarray,
        camera_id: str = "cam-01",
        video_timestamp_sec: float = 0.0,
        session_id: str | None = None,
        vehicle_classes_by_id: dict[int, str] | None = None,
        skip_buffer_push: bool = False,
    ) -> list[dict[str, Any]]:
        generated: list[dict[str, Any]] = []
        if not skip_buffer_push:
            self.push_frame(annotated_frame)

        for status in statuses:
            if not status.alert_triggered:
                continue

            pair = (int(status.person_id), int(status.vehicle_id))
            last_beh_ts = self._recent_alert_pairs.get(pair, -1e9)
            if abs(video_timestamp_sec - last_beh_ts) < 10.0:
                # Avoid duplicate notification for same pair already elevated by behavioral engine
                continue

            alert_uid = f"alert_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            snapshot_rel, clip_rel = self._capture_evidence(alert_uid, annotated_frame)
            v_class = (vehicle_classes_by_id or {}).get(status.vehicle_id)

            alert_record: dict[str, Any] = {
                "alert_uid": alert_uid,
                "session_id": session_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "video_timestamp_sec": round(video_timestamp_sec, 2),
                "camera_id": camera_id,
                "person_track_id": status.person_id,
                "vehicle_track_id": status.vehicle_id,
                "vehicle_class": v_class,
                "target_vehicle_id": status.vehicle_id,
                "target_vehicle_class": v_class,
                "activity_type": status.activity_type,
                "severity": self._determine_severity(status),
                "state": status.state.value,
                "duration_sec": round(status.duration_sec, 2),
                "approach_count": status.approach_count,
                "confidence": round(status.confidence, 3),
                "heuristic_risk_score": round(min(100.0, 30.0 + status.duration_sec * 2.5), 1),
                "evidence_reliability": "MEDIUM",
                "risk_explanation": status.activity_type,
                "spatial_method": status.method,
                "review_status": "PENDING_REVIEW",
                "snapshot_path": snapshot_rel,
                "clip_path": clip_rel,
                "details": status.details,
            }

            if self.on_alert_callback is not None:
                try:
                    self.on_alert_callback(alert_record)
                except Exception as exc:
                    logger.error("Alert persistence callback failed: %s", exc)

            self._send_smtp_email_if_enabled(alert_record)
            generated.append(alert_record)

        return generated
