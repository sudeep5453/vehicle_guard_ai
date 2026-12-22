"""Comprehensive Phase 15 automated end-to-end verification tests for VEHICLE GUARD AI."""

from __future__ import annotations

import base64
import struct
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.database import (
    AlertRecord,
    DetectionEventRecord,
    DetectionSession,
    PerformanceMetricRecord,
    PersonTrackRecord,
    ReviewHistoryRecord,
    SessionLocal,
    VehicleTrackRecord,
    init_db,
)
from backend.main import app
from backend.services.detection_service import detection_service
from computer_vision.activity_detector import ActivityDetector
from computer_vision.alert_manager import AlertManager
from computer_vision.tracker import SurveillanceTracker
from computer_vision.types import (
    ActivityState,
    Detection,
    SpatialProximityResult,
    TrackedObject,
)
from computer_vision.video_processor import sanitize_source_url


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c
    try:
        detection_service.stop_live()
    except Exception:
        pass
    # Clean up test-only records created by this E2E module so DB stays tidy
    db = SessionLocal()
    try:
        from backend.database import CameraRecord, VideoJob

        test_cams = ["cam-rtsp-test", "cam-browser-test", "cam-e2e-vid", "cam-cycle"]
        test_sess_ids = [
            r[0]
            for r in db.query(DetectionSession.session_id)
            .filter(DetectionSession.camera_id.in_(test_cams))
            .all()
        ]
        if test_sess_ids:
            db.query(VehicleTrackRecord).filter(VehicleTrackRecord.session_id.in_(test_sess_ids)).delete(synchronize_session=False)
            db.query(PersonTrackRecord).filter(PersonTrackRecord.session_id.in_(test_sess_ids)).delete(synchronize_session=False)
            db.query(DetectionEventRecord).filter(DetectionEventRecord.session_id.in_(test_sess_ids)).delete(synchronize_session=False)
            db.query(PerformanceMetricRecord).filter(PerformanceMetricRecord.session_id.in_(test_sess_ids)).delete(synchronize_session=False)
            db.query(DetectionSession).filter(DetectionSession.session_id.in_(test_sess_ids)).delete(synchronize_session=False)
        db.query(CameraRecord).filter(CameraRecord.camera_id.in_(test_cams)).delete(synchronize_session=False)
        db.query(VideoJob).filter(VideoJob.filename.like("%pytest_cancel_sample%")).delete(synchronize_session=False)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def test_offline_state_has_no_fabricated_live_data(client: TestClient):
    """TEST 1: Without an active camera, live counts/FPS must explicitly report unavailable/OFFLINE."""
    detection_service.stop_live()
    r_status = client.get("/api/detection/status")
    assert r_status.status_code == 200
    st = r_status.json()
    assert st["status"] in ("OFFLINE", "STOPPED")
    assert st["running"] is False
    assert st["is_live_data"] is False
    assert st["vehicle_count"] is None
    assert st["person_count"] is None
    assert st["fps"] is None

    r_dash = client.get("/api/dashboard")
    assert r_dash.status_code == 200
    dash = r_dash.json()
    assert dash["summary"]["is_live_data"] is False
    assert dash["summary"]["total_vehicles"] is None
    assert dash["summary"]["total_pedestrians"] is None
    assert dash["summary"]["current_fps"] is None

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["app"] == "VEHICLE GUARD AI"


def test_rtsp_credential_redaction_and_camera_endpoints(client: TestClient):
    """Ensure camera passwords/RTSP secrets never leak in responses or errors."""
    raw_url = "rtsp://admin:SuperSecretPass99@192.168.1.55:554/stream1"
    masked = sanitize_source_url(raw_url)
    assert "SuperSecretPass99" not in masked
    assert "admin" not in masked
    assert masked == "rtsp://***@192.168.1.55:554/stream1"

    r_reg = client.post(
        "/api/cameras",
        json={
            "camera_id": "cam-rtsp-test",
            "name": "Gate CCTV",
            "source_type": "rtsp",
            "source_target": raw_url,
        },
    )
    assert r_reg.status_code == 200
    body = r_reg.json()
    assert "SuperSecretPass99" not in body["source_target"]
    assert body["source_target"] == "rtsp://***@192.168.1.55:554/stream1"

    r_cams = client.get("/api/cameras")
    assert r_cams.status_code == 200
    assert "discovered" in r_cams.json() and "registered" in r_cams.json()


def test_browser_webcam_empty_scene_returns_real_zero_and_lifecycle(client: TestClient):
    """TEST 5 & TEST 7: Valid empty scene gives real 0 counts; pause/resume/stop releases workers cleanly."""
    r_start = client.post(
        "/api/detection/start",
        json={"source_type": "browser_webcam", "camera_id": "cam-browser-test", "spatial_mode": "adaptive_perspective"},
    )
    assert r_start.status_code == 200
    sess_id = r_start.json()["status"]["session_id"]
    assert sess_id

    # Encode a blank frame (valid empty scene -> must report 0 vehicles & 0 persons)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    b64 = "data:image/jpeg;base64," + base64.b64encode(bytes(buf)).decode("ascii")

    r_push = client.post(
        "/api/detection/browser-frame",
        json={"frame_b64": b64, "camera_id": "cam-browser-test", "session_id": sess_id},
    )
    assert r_push.status_code == 200
    assert r_push.json()["accepted"] is True

    # Wait briefly for inference worker to finish that frame
    deadline = time.time() + 10.0
    snap = None
    while time.time() < deadline:
        r_live = client.get("/api/detection/live")
        snap = r_live.json()
        if snap.get("is_live_data") and snap.get("frame_id", 0) >= 1:
            break
        time.sleep(0.1)

    assert snap is not None and snap["is_live_data"] is True
    assert snap["vehicle_count"] == 0
    assert snap["person_count"] == 0
    assert snap["fps"] is not None and snap["fps"] > 0

    # Manual snapshot & Pause/Resume
    r_snap = client.post("/api/detection/snapshot")
    assert r_snap.status_code == 200
    snap_path = Path(r_snap.json()["snapshot_path"])
    assert snap_path.exists()
    snap_path.unlink(missing_ok=True)

    assert client.post("/api/detection/pause").json()["status"]["paused"] is True
    assert client.post("/api/detection/resume").json()["status"]["paused"] is False

    # Stop & verify cleanup
    r_stop = client.post("/api/detection/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["status"]["running"] is False
    assert r_stop.json()["status"]["is_live_data"] is False

    # Check history & analytics endpoints got persisted cleanly
    assert client.get("/api/detection/history").status_code == 200
    assert client.get("/api/vehicles/statistics").status_code == 200
    assert client.get("/api/analytics?range=15m").status_code == 200


def test_real_video_inference_tracking_and_binary_websocket(client: TestClient):
    """TEST 3, 4 & 8: Real demo/parking video inference -> ByteTrack consistent IDs + WS binary & JSON sync."""
    demo_vids = sorted(Path("datasets/demo").glob("*.mp4"))
    if not demo_vids:
        pytest.skip("No demo video found in datasets/demo/")
    target_vid = next((p for p in demo_vids if "parking" in p.name.lower()), demo_vids[0])

    baseline_threads = threading.active_count()

    with (
        client.websocket_connect("/ws/video?encoding=binary") as ws_vid,
        client.websocket_connect("/ws/detections") as ws_det,
        client.websocket_connect("/ws/stats") as ws_stat,
    ):
        r_start = client.post(
            "/api/detection/start",
            json={
                "source_type": "local",
                "source_path": str(target_vid),
                "camera_id": "cam-e2e-vid",
                "spatial_mode": "adaptive_perspective",
                "loop_video": True,
            },
        )
        assert r_start.status_code == 200

        det_msg = None
        bin_frame_id = None
        for _ in range(40):
            raw_det = ws_det.receive_json()
            if raw_det.get("type") == "detection_update":
                det_msg = raw_det
                break
        assert det_msg is not None
        assert det_msg["is_live_data"] is True
        assert det_msg["frame_width"] > 0 and det_msg["frame_height"] > 0
        assert isinstance(det_msg["class_counts"], dict)
        assert "fps" in det_msg and det_msg["fps"] > 0

        # Binary frame header contains 4-byte frame_id + valid JPEG bytes
        bin_pkt = ws_vid.receive_bytes()
        assert len(bin_pkt) > 100
        bin_frame_id = struct.unpack(">I", bin_pkt[:4])[0]
        assert bin_frame_id >= 1
        assert bin_pkt[4:6] == b"\xff\xd8"  # JPEG SOI marker

        stat_msg = ws_stat.receive_json()
        assert stat_msg.get("type") == "stats_update"

        # Let stream run for a second to confirm stable unique vehicle counting (not counting per frame)
        time.sleep(1.0)
        v_live = client.get("/api/vehicles/live").json()
        assert v_live["is_live_data"] is True
        assert v_live["unique_vehicle_count"] <= max(50, det_msg["frame_id"])

        client.post("/api/detection/stop")

    # Start & Stop repeatedly -> confirm no worker thread leak
    for _ in range(2):
        r = client.post(
            "/api/detection/start",
            json={"source_type": "local", "source_path": str(target_vid), "camera_id": "cam-cycle"},
        )
        assert r.status_code == 200
        time.sleep(0.2)
        assert client.post("/api/detection/stop").status_code == 200

    time.sleep(0.3)
    assert threading.active_count() <= baseline_threads + 3


def test_tracker_unique_count_and_activity_resolved_state():
    """TEST 4 & 9: Consistent track ID across frames + Activity RESOLVED on departure & post-event clip flush."""
    tracker = SurveillanceTracker(min_hits=1, max_time_lost_sec=2.0)
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    for i in range(10):
        det_car = Detection(bbox=(200, 180, 380, 290), class_id=1, class_name="car", confidence=0.92)
        tracks = tracker.update([det_car], timestamp_sec=i * 0.2, frame=frame)
        assert len(tracks) == 1 and tracks[0].track_id == 1
    assert tracker.unique_vehicle_count == 1

    act_det = ActivityDetector(
        proximity_warning_sec=2.0,
        loitering_warning_sec=6.0,
        extended_interaction_sec=12.0,
        alert_cooldown_sec=30.0,
        departure_reset_sec=1.5,
    )
    person = TrackedObject(track_id=2, class_id=0, class_name="person", bbox=(170, 170, 210, 280), confidence=0.9)
    car = TrackedObject(track_id=1, class_id=1, class_name="car", bbox=(200, 180, 380, 290), confidence=0.95, is_parked=True)
    tracks_map = {1: car, 2: person}

    prox_on = [SpatialProximityResult(person_id=2, vehicle_id=1, method="adaptive_perspective", is_proximate=True, distance_px=10.0, threshold_px=60.0, normalized_distance=0.2)]
    prox_off = [SpatialProximityResult(person_id=2, vehicle_id=1, method="adaptive_perspective", is_proximate=False, distance_px=240.0, threshold_px=60.0, normalized_distance=4.0)]

    assert act_det.update(prox_on, tracks_map, 0.0)[0].state == ActivityState.NORMAL
    assert act_det.update(prox_on, tracks_map, 2.5)[0].state == ActivityState.PROXIMITY
    st_alert = act_det.update(prox_on, tracks_map, 7.0)[0]
    assert st_alert.state == ActivityState.ALERT and st_alert.alert_triggered is True
    # Departure > departure_reset_sec transitions to RESOLVED
    st_res = act_det.update(prox_off, tracks_map, 9.0)[0]
    assert st_res.state == ActivityState.RESOLVED

    # Post-event clip buffer flush test
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = AlertManager(evidence_dir=tmpdir, clip_buffer_frames=10, post_event_frames=4, clip_fps=10.0)
        dummy_fr = np.full((240, 320, 3), 50, dtype=np.uint8)
        for _ in range(6):
            mgr.push_frame(dummy_fr)
        alerts = mgr.handle_activities([st_alert], dummy_fr, camera_id="t-cam", video_timestamp_sec=7.0, session_id="s-1")
        assert len(alerts) == 1
        mgr.flush_pending_clips()
        assert (Path(tmpdir) / "clips" / f"{alerts[0]['alert_uid']}.mp4").exists()


def test_video_job_progress_cancel_and_csv_download(client: TestClient):
    """Upload valid video -> complete, export CSV, and also verify cancel endpoint on queued/active job."""
    tmp_vid = Path("uploads/pytest_cancel_sample.mp4")
    tmp_vid.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(8):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    uploaded_path = None
    job_uid = ""
    try:
        with open(tmp_vid, "rb") as vf:
            r_up = client.post(
                "/api/upload",
                files={"file": ("pytest_cancel_sample.mp4", vf, "video/mp4")},
                data={"spatial_mode": "fixed_2d", "auto_process": "true"},
            )
        assert r_up.status_code == 200
        job_uid = r_up.json()["job"]["job_uid"]
        uploaded_path = Path(r_up.json()["path"])

        r_prog = client.get(f"/api/video/{job_uid}/progress")
        assert r_prog.status_code == 200

        # Wait cleanly for job completion so OpenCV & FFmpeg handles close before cleanup
        deadline = time.time() + 45.0
        final_st = None
        while time.time() < deadline:
            final_st = client.get(f"/api/video/{job_uid}/progress").json()
            if final_st["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                break
            time.sleep(0.25)

        assert final_st is not None and final_st["status"] == "COMPLETED"

        r_csv = client.get(f"/api/video/{job_uid}/download?format=csv")
        assert r_csv.status_code == 200
        assert "timestamp_sec,frame,vehicles" in r_csv.text

        r_cancel = client.post(f"/api/video/{job_uid}/cancel")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "CANCELLED"
    finally:
        tmp_vid.unlink(missing_ok=True)
        # Ensure processed video & uploaded source finish writing cleanly before removing test artifacts
        if uploaded_path:
            for _ in range(25):
                try:
                    uploaded_path.unlink(missing_ok=True)
                    break
                except PermissionError:
                    time.sleep(0.2)
        if processed_path := Path(f"results/processed_videos/{job_uid}_processed.mp4"):
            processed_path.unlink(missing_ok=True)
