"""Unit & integration tests for Computer Vision modules: YOLO11, Tracking, Spatial Methods, Depth, Activity, Alerts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from computer_vision.activity_detector import ActivityDetector
from computer_vision.adaptive_perspective import AdaptivePerspectiveAnalyzer
from computer_vision.alert_manager import AlertManager
from computer_vision.depth_estimation import MonocularDepthEstimator
from computer_vision.depth_verification import DepthVerificationAnalyzer
from computer_vision.detector import YOLO11Detector
from computer_vision.fixed_distance import FixedDistanceAnalyzer
from computer_vision.parked_vehicle import ParkedVehicleDetector
from computer_vision.tracker import SurveillanceTracker
from computer_vision.types import (
    ActivityState,
    Detection,
    TrackedObject,
)


def test_yolo11_model_loading_and_coco_remapping():
    model_p = Path("models/yolo11n.pt")
    if not model_p.exists():
        pytest.skip("models/yolo11n.pt not present yet")

    detector = YOLO11Detector(model_path=model_p, use_custom_if_available=False, device="cpu")
    assert detector._is_coco_model is True
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    dets = detector.detect(blank)
    assert isinstance(dets, list)
    assert detector.last_inference_ms > 0.0
    detector.release()


def test_yolo11_detects_real_objects_if_demo_exists():
    model_p = Path("models/yolo11n.pt")
    demo_vids = list(Path("datasets/demo").glob("*.mp4"))
    if not model_p.exists() or not demo_vids:
        pytest.skip("Model or demo video unavailable")

    cap = cv2.VideoCapture(str(demo_vids[0]))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    detector = YOLO11Detector(model_path=model_p, use_custom_if_available=False, device="cpu", confidence_threshold=0.25)
    dets = detector.detect(frame)
    for d in dets:
        assert d.class_id in (0, 1, 2, 3, 4, 5)
        assert d.class_name in {"person", "car", "motorcycle", "truck", "bus", "bicycle"}
        assert d.confidence >= 0.25
    detector.release()


def test_tracker_bytetrack_two_stage_and_ocsort_recovery():
    tracker = SurveillanceTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.15,
        min_hits=1,
        max_time_lost_sec=2.0,
    )
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    frame[150:250, 100:140] = (40, 180, 90)
    frame[180:280, 320:460] = (180, 70, 50)

    # Frame 0: high-confidence person & car
    t0_dets = [
        Detection(bbox=(100, 150, 140, 250), class_id=0, class_name="person", confidence=0.85),
        Detection(bbox=(320, 180, 460, 280), class_id=1, class_name="car", confidence=0.90),
    ]
    tracks0 = tracker.update(t0_dets, timestamp_sec=0.0, frame=frame)
    assert len(tracks0) == 2
    p_id = next(t.track_id for t in tracks0 if t.is_person)
    v_id = next(t.track_id for t in tracks0 if t.is_vehicle)
    assert p_id != v_id

    # Frame 1: person confidence drops to ByteTrack low-confidence band (0.20)
    t1_dets = [
        Detection(bbox=(104, 150, 144, 250), class_id=0, class_name="person", confidence=0.20),
        Detection(bbox=(320, 180, 460, 280), class_id=1, class_name="car", confidence=0.92),
    ]
    tracks1 = tracker.update(t1_dets, timestamp_sec=0.1, frame=frame)
    assert any(t.track_id == p_id for t in tracks1)

    # Frame 2: person completely occluded (missing) -> goes lost
    tracks2 = tracker.update(
        [Detection(bbox=(320, 180, 460, 280), class_id=1, class_name="car", confidence=0.91)],
        timestamp_sec=0.4,
        frame=frame,
    )
    assert not any(t.track_id == p_id for t in tracks2)

    # Frame 3: person reappears slightly shifted -> OC-SORT observation recovery restores same ID
    tracks3 = tracker.update(
        [
            Detection(bbox=(112, 150, 152, 250), class_id=0, class_name="person", confidence=0.80),
            Detection(bbox=(320, 180, 460, 280), class_id=1, class_name="car", confidence=0.91),
        ],
        timestamp_sec=0.7,
        frame=frame,
    )
    assert any(t.track_id == p_id for t in tracks3)


def test_parked_vehicle_detection_over_time_window():
    parked = ParkedVehicleDetector(parked_window_sec=3.0, max_displacement_ratio=0.15, min_observation_sec=1.5)
    car_stationary = TrackedObject(
        track_id=1,
        class_id=1,
        class_name="car",
        bbox=(200, 200, 360, 300),
        confidence=0.9,
        history=[(0.0, 280, 250), (1.0, 281, 250), (2.0, 280, 251), (3.1, 281, 250)],
    )
    car_moving = TrackedObject(
        track_id=2,
        class_id=1,
        class_name="car",
        bbox=(450, 200, 610, 300),
        confidence=0.9,
        history=[(0.0, 200, 250), (1.0, 300, 250), (2.0, 420, 250), (3.1, 530, 250)],
    )
    parked.update([car_stationary, car_moving], timestamp_sec=3.1)
    assert car_stationary.is_parked is True
    assert car_moving.is_parked is False


def test_fixed_2d_vs_adaptive_perspective_false_alarm_rejection():
    # Foreground parked car: wide & tall at bottom of frame
    fg_car = TrackedObject(
        track_id=1, class_id=1, class_name="car", bbox=(200, 280, 500, 460), confidence=0.95, is_parked=True
    )
    # Distant background pedestrian whose box appears near top of car in 2D, small height (55px vs car 180px)
    distant_person = TrackedObject(
        track_id=2, class_id=0, class_name="person", bbox=(330, 190, 355, 245), confidence=0.85
    )

    fixed = FixedDistanceAnalyzer(distance_threshold_px=250.0)
    res_fixed = fixed.evaluate_pair(distant_person, fg_car)
    # Fixed Euclidean threshold fires a false positive (dist ~215 <= 250)
    assert res_fixed.is_proximate is True

    adaptive = AdaptivePerspectiveAnalyzer(adaptive_distance_ratio=0.95)
    res_adapt = adaptive.evaluate_pair(distant_person, fg_car, frame_height=540)
    assert res_adapt.is_proximate is False
    assert res_adapt.rejected_by_perspective is True


def test_depth_estimation_and_depth_verification():
    dpt_dir = Path("models/dpt-large")
    if not (dpt_dir / "config.json").exists():
        pytest.skip("models/dpt-large not downloaded yet")

    estimator = MonocularDepthEstimator(local_model_dir=dpt_dir, device="cpu", inference_interval=3)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[180:, :] = (80, 80, 80)
    cv2.rectangle(img, (200, 170), (380, 300), (60, 100, 170), -1)

    dmap0, cmap0, lat0, cached0 = estimator.estimate_depth_map(img, frame_index=0)
    assert dmap0.shape == (360, 640)
    assert float(dmap0.min()) >= 0.0 and float(dmap0.max()) <= 1.0
    assert cmap0.shape == (360, 640, 3)
    assert lat0 > 0.0 and cached0 is False

    # Frame 1 should hit depth cache
    dmap1, _, lat1, cached1 = estimator.estimate_depth_map(img, frame_index=1)
    assert cached1 is True and lat1 == 0.0
    assert np.allclose(dmap0, dmap1)

    # Verify DepthVerification rejects mismatched relative depth planes
    synthetic_depth = np.full((360, 640), 0.20, dtype=np.float32)
    synthetic_depth[200:340, 200:420] = 0.85  # foreground car is very close (0.85)
    synthetic_depth[160:240, 240:270] = 0.20  # person is far in background (0.20)

    fg_car = TrackedObject(track_id=1, class_id=1, class_name="car", bbox=(200, 200, 420, 340), confidence=0.9, is_parked=True)
    bg_person = TrackedObject(track_id=2, class_id=0, class_name="person", bbox=(240, 160, 270, 240), confidence=0.9)

    adaptive = AdaptivePerspectiveAnalyzer(adaptive_distance_ratio=1.2)
    verif = DepthVerificationAnalyzer(adaptive, estimator, depth_diff_threshold=0.18)
    res = verif.evaluate_pair(bg_person, fg_car, depth_map=synthetic_depth, frame_height=360)
    assert res.depth_difference is not None and res.depth_difference > 0.4
    assert res.is_proximate is False
    estimator.release()


def test_activity_detector_real_time_state_machine_and_alerts():
    detector = ActivityDetector(
        proximity_warning_sec=3.0,
        loitering_warning_sec=10.0,
        extended_interaction_sec=20.0,
        alert_cooldown_sec=30.0,
        departure_reset_sec=2.0,
    )
    person = TrackedObject(track_id=1, class_id=0, class_name="person", bbox=(100, 100, 140, 200), confidence=0.9)
    car = TrackedObject(track_id=2, class_id=1, class_name="car", bbox=(145, 110, 290, 210), confidence=0.95, is_parked=True)
    tracks_by_id = {1: person, 2: car}

    from computer_vision.types import SpatialProximityResult

    prox_true = [
        SpatialProximityResult(
            person_id=1, vehicle_id=2, method="adaptive_perspective",
            is_proximate=True, distance_px=12.0, threshold_px=60.0, normalized_distance=0.2,
        )
    ]

    # t=0s -> NORMAL
    st0 = detector.update(prox_true, tracks_by_id, timestamp_sec=0.0)[0]
    assert st0.state == ActivityState.NORMAL

    # t=4.0s -> PROXIMITY (Yellow)
    st4 = detector.update(prox_true, tracks_by_id, timestamp_sec=4.0)[0]
    assert st4.state == ActivityState.PROXIMITY

    # t=11.0s -> LOITERING / ALERT triggered (cooldown permits)
    st11 = detector.update(prox_true, tracks_by_id, timestamp_sec=11.0)[0]
    assert st11.state in (ActivityState.LOITERING, ActivityState.ALERT)
    assert st11.alert_triggered is True

    # t=15.0s -> duplicate alert suppressed by 30s cooldown
    st15 = detector.update(prox_true, tracks_by_id, timestamp_sec=15.0)[0]
    assert st15.alert_triggered is False

    # AlertManager snapshot & clip saving
    with tempfile.TemporaryDirectory() as tmpdir:
        saved = []
        mgr = AlertManager(evidence_dir=tmpdir, clip_buffer_frames=10, clip_fps=10.0, on_alert_callback=saved.append)
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        for _ in range(6):
            mgr.push_frame(frame)
        alerts = mgr.handle_activities([st11], frame, camera_id="test-cam", video_timestamp_sec=11.0)
        assert len(alerts) == 1 and len(saved) == 1
        assert (Path(tmpdir) / "snapshots" / f"{alerts[0]['alert_uid']}.jpg").exists()
        assert (Path(tmpdir) / "clips" / f"{alerts[0]['alert_uid']}.mp4").exists()
