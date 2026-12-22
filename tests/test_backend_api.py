"""FastAPI backend API, SQLite persistence, upload validation, and WebSocket tests."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.database import AlertRecord, HumanReviewRecord, ReviewHistoryRecord, SessionLocal, init_db
from backend.main import app


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def test_health_and_dashboard_endpoints(client: TestClient):
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["app"] == "VEHICLE GUARD AI"
    assert "hardware" in body

    r_dash = client.get("/api/dashboard")
    assert r_dash.status_code == 200
    d = r_dash.json()
    assert "summary" in d and "live" in d and "recent_events" in d


def test_settings_get_and_update(client: TestClient):
    r1 = client.get("/api/settings")
    assert r1.status_code == 200
    orig_conf = r1.json()["settings"]["confidence_threshold"]

    r2 = client.put("/api/settings", json={"confidence_threshold": 0.42})
    assert r2.status_code == 200
    assert r2.json()["settings"]["confidence_threshold"] == pytest.approx(0.42, abs=1e-4)

    # Restore original threshold
    client.put("/api/settings", json={"confidence_threshold": orig_conf})


def test_alerts_crud_review_and_csv_export(client: TestClient):
    db = SessionLocal()
    rec = AlertRecord(
        alert_uid="test_alert_001",
        camera_id="cam-test",
        person_track_id=1,
        vehicle_track_id=2,
        activity_type="Prolonged loitering near parked vehicle",
        severity="MEDIUM",
        state="ALERT",
        duration_sec=12.5,
        confidence=0.88,
        spatial_method="adaptive_perspective",
        review_status="PENDING_REVIEW",
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    alert_id = rec.id
    db.close()

    try:
        r_list = client.get("/api/alerts")
        assert r_list.status_code == 200
        assert any(a["alert_uid"] == "test_alert_001" for a in r_list.json()["alerts"])

        r_get = client.get(f"/api/alerts/{alert_id}")
        assert r_get.status_code == 200

        r_patch = client.patch(
            f"/api/alerts/{alert_id}",
            json={"review_status": "DISMISSED_FALSE_ALARM", "reviewer_notes": "Owner verified"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["review_status"] == "DISMISSED_FALSE_ALARM"

        r_csv = client.get("/api/alerts/export")
        assert r_csv.status_code == 200
        assert "test_alert_001" in r_csv.text
    finally:
        db = SessionLocal()
        row = db.query(AlertRecord).filter(AlertRecord.id == alert_id).first()
        if row:
            db.delete(row)
        db.query(ReviewHistoryRecord).filter(ReviewHistoryRecord.alert_uid == "test_alert_001").delete()
        db.query(HumanReviewRecord).filter(HumanReviewRecord.alert_uid == "test_alert_001").delete()
        db.commit()
        db.close()


def test_upload_validation_and_datasets_metrics_endpoints(client: TestClient):
    # Invalid extension rejected cleanly
    bad_file = io.BytesIO(b"not a video")
    r_bad = client.post("/api/upload", files={"file": ("evil.exe", bad_file, "application/octet-stream")})
    assert r_bad.status_code == 400

    # Valid tiny MP4 upload (without triggering heavy background if auto_process=false)
    tmp_vid = Path("uploads/pytest_sample.mp4")
    tmp_vid.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    try:
        with open(tmp_vid, "rb") as vf:
            r_ok = client.post(
                "/api/upload",
                files={"file": ("pytest_sample.mp4", vf, "video/mp4")},
                data={"spatial_mode": "fixed_2d", "auto_process": "false"},
            )
        assert r_ok.status_code == 200
        uploaded_name = r_ok.json()["filename"]
        (Path("uploads") / uploaded_name).unlink(missing_ok=True)
    finally:
        tmp_vid.unlink(missing_ok=True)

    assert client.get("/api/datasets").status_code == 200
    assert client.get("/api/training/status").status_code == 200
    assert client.get("/api/metrics").status_code == 200
    assert client.get("/api/detection/status").status_code == 200


def test_websocket_channels_connect(client: TestClient):
    with client.websocket_connect("/ws/video"):
        pass
    with client.websocket_connect("/ws/alerts"):
        pass
    with client.websocket_connect("/ws/training"):
        pass
