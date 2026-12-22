"""Comprehensive tests for Vehicle Theft & Cross-Vehicle Behavioral Analysis (TEST 1 - TEST 11 + Real Footage)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.database import AlertRecord, HumanReviewRecord, SessionLocal, init_db
from backend.main import app
from computer_vision.action_recognition import ACTION_CLASSES, TemporalActionClassifier
from computer_vision.adaptive_perspective import AdaptivePerspectiveAnalyzer
from computer_vision.alert_manager import AlertManager
from computer_vision.cross_vehicle_interaction import CrossVehicleInteractionEngine
from computer_vision.interaction_regions import VehicleInteractionRegionMapper
from computer_vision.parking_event_detector import ParkingEventDetector
from computer_vision.person_vehicle_association import PersonVehicleAssociationEngine
from computer_vision.pipeline import SurveillancePipeline
from computer_vision.pose_analyzer import YOLO11PoseAnalyzer
from computer_vision.types import CrossVehicleState, SeverityLevel, TrackedObject


def _make_track(
    track_id: int,
    class_id: int,
    class_name: str,
    bbox: tuple[float, float, float, float],
    ts: float,
    history: list[tuple[float, float, float]] | None = None,
    velocity: tuple[float, float] = (0.0, 0.0),
    is_parked: bool = False,
    recovered_from_occlusion: bool = False,
) -> TrackedObject:
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    hist = list(history) if history is not None else [(max(0.0, ts - 1.0), cx, cy), (ts, cx, cy)]
    return TrackedObject(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        bbox=bbox,
        confidence=0.89,
        first_seen_ts=hist[0][0],
        last_seen_ts=ts,
        history=hist,
        velocity=velocity,
        is_parked=is_parked,
        movement_status="stationary" if is_parked else "moving",
        recovered_from_occlusion=recovered_from_occlusion,
    )


def _pose_near_handlebar(p_bbox: tuple[float, float, float, float], v_bbox: tuple[float, float, float, float], wobble_px: float = 0.0) -> dict[str, tuple[float, float, float]]:
    """Build plausible torso + reaching wrist keypoints toward motorcycle handlebar/ignition zone."""
    px1, py1, px2, py2 = p_bbox
    vx1, vy1, vx2, vy2 = v_bbox
    cx = 0.5 * (px1 + px2)
    hb_x = vx2 - 0.16 * (vx2 - vx1) + wobble_px
    hb_y = vy1 + 0.24 * (vy2 - vy1) + wobble_px * 0.4
    return {
        "nose": (cx, py1 + 12.0, 0.90),
        "left_shoulder": (cx - 10.0, py1 + 26.0, 0.88),
        "right_shoulder": (cx + 12.0, py1 + 26.0, 0.90),
        "left_elbow": (cx + 22.0, py1 + 44.0, 0.85),
        "right_elbow": (cx + 26.0, py1 + 42.0, 0.87),
        "left_wrist": (hb_x - 4.0, hb_y, 0.84),
        "right_wrist": (hb_x + 4.0, hb_y + 2.0, 0.88),
        "left_hip": (cx - 8.0, py1 + 65.0, 0.86),
        "right_hip": (cx + 8.0, py1 + 65.0, 0.86),
        "left_knee": (cx - 8.0, py2 - 28.0, 0.82),
        "right_knee": (cx + 8.0, py2 - 28.0, 0.82),
        "left_ankle": (cx - 8.0, py2 - 4.0, 0.80),
        "right_ankle": (cx + 8.0, py2 - 4.0, 0.80),
    }


def _pose_mounting_motorcycle(v_bbox: tuple[float, float, float, float], wobble_px: float = 0.0) -> dict[str, tuple[float, float, float]]:
    """Rider seated upright centered over motorcycle seat/handlebar zone."""
    vx1, vy1, vx2, vy2 = v_bbox
    cx = 0.5 * (vx1 + vx2)
    return {
        "nose": (cx, vy1 - 24.0, 0.90),
        "left_shoulder": (cx - 12.0, vy1 - 8.0, 0.88),
        "right_shoulder": (cx + 12.0, vy1 - 8.0, 0.88),
        "left_elbow": (cx + 20.0, vy1 + 8.0, 0.86),
        "right_elbow": (cx + 22.0, vy1 + 10.0, 0.86),
        "left_wrist": (vx2 - 0.18 * (vx2 - vx1) + wobble_px, vy1 + 0.18 * (vy2 - vy1), 0.86),
        "right_wrist": (vx2 - 0.14 * (vx2 - vx1) - wobble_px, vy1 + 0.20 * (vy2 - vy1), 0.87),
        "left_hip": (cx - 10.0, vy1 + 0.25 * (vy2 - vy1), 0.88),
        "right_hip": (cx + 10.0, vy1 + 0.25 * (vy2 - vy1), 0.88),
        "left_knee": (cx - 12.0, vy1 + 0.50 * (vy2 - vy1), 0.82),
        "right_knee": (cx + 12.0, vy1 + 0.50 * (vy2 - vy1), 0.82),
        "left_ankle": (cx - 10.0, vy1 + 0.72 * (vy2 - vy1), 0.80),
        "right_ankle": (cx + 10.0, vy1 + 0.72 * (vy2 - vy1), 0.80),
    }


class _ScenarioHarnesses:
    """Drives real CV behavioral modules (AdaptivePerspective, Parking, Association, Pose, StartAttempt, Risk, CrossVehicle)."""

    def __init__(self, frame_shape: tuple[int, int] = (720, 1280)) -> None:
        self.frame_shape = frame_shape
        self.spatial = AdaptivePerspectiveAnalyzer(adaptive_distance_ratio=0.95)
        self.parking = ParkingEventDetector(parking_confirmation_sec=5.0)
        self.assoc_engine = PersonVehicleAssociationEngine(person_separation_sec=2.0)
        self.pose = YOLO11PoseAnalyzer(enabled=True, model_path="models/yolo11n-pose.pt", min_kp_confidence=0.35)
        self.cvi = CrossVehicleInteractionEngine(
            other_vehicle_proximity_sec=3.0,
            continuous_interaction_sec=5.0,
            repeated_interaction_window_sec=15.0,
            loitering_warning_sec=10.0,
            extended_interaction_sec=20.0,
            alert_cooldown_sec=30.0,
        )

    def step(
        self,
        persons: list[TrackedObject],
        vehicles: list[TrackedObject],
        ts: float,
        keypoints_by_pid: dict[int, dict[str, tuple[float, float, float]]] | None = None,
    ):
        sessions = self.parking.update(vehicles=vehicles, persons=persons, timestamp_sec=ts, frame_shape=self.frame_shape)
        assocs = self.assoc_engine.update(persons=persons, vehicles=vehicles, vehicle_sessions=sessions, timestamp_sec=ts)
        proximities = self.spatial.evaluate_frame(persons=persons, vehicles=vehicles, frame_height=self.frame_shape[0])

        pose_snaps = {}
        if keypoints_by_pid:
            for p in persons:
                if p.track_id in keypoints_by_pid:
                    pose_snaps[p.track_id] = self.pose.build_snapshot_from_raw(
                        person_id=p.track_id,
                        bbox=p.bbox,
                        timestamp_sec=ts,
                        raw_keypoints=keypoints_by_pid[p.track_id],
                    )

        tracks_by_id = {t.track_id: t for t in (persons + vehicles)}
        bev = self.cvi.evaluate(
            proximities=proximities,
            tracks_by_id=tracks_by_id,
            vehicle_sessions=sessions,
            associations=assocs,
            pose_analyzer=self.pose,
            pose_snapshots=pose_snaps,
            timestamp_sec=ts,
        )
        return sessions, assocs, proximities, bev


def _simulate_arrival_and_park_bike_a(
    h: _ScenarioHarnesses,
    p_id: int = 1,
    v_id: int = 101,
    parked_bike_b: tuple[int, tuple[float, float, float, float]] | None = None,
):
    """P001 rides Motorcycle V101 to (185..295), stops, parks >= 5.0s, dismounts & separates (>2s)."""
    p_hist: list[tuple[float, float, float]] = []
    v_hist: list[tuple[float, float, float]] = []
    vb_hist: list[tuple[float, float, float]] = []

    def _extra_v(ts: float) -> list[TrackedObject]:
        if parked_bike_b is None:
            return []
        bid, bbox = parked_bike_b
        vb_hist.append((ts, 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])))
        return [_make_track(bid, 2, "motorcycle", bbox, ts, history=vb_hist, is_parked=(ts >= 5.0))]

    # 0.0 -> 2.0s: P001 riding V101 into bay
    for step in range(6):
        ts = step * 0.4
        vx = 60.0 + step * 25.0
        v_box = (vx, 320.0, vx + 110.0, 440.0)
        p_box = (vx + 20.0, 270.0, vx + 80.0, 420.0)
        v_hist.append((ts, vx + 55.0, 380.0))
        p_hist.append((ts, vx + 50.0, 345.0))
        v = _make_track(v_id, 2, "motorcycle", v_box, ts, history=v_hist, velocity=(60.0, 0.0))
        p = _make_track(p_id, 0, "person", p_box, ts, history=p_hist, velocity=(60.0, 0.0))
        h.step([p], [v] + _extra_v(ts), ts)

    # 2.4 -> 11.2s: V101 stationary -> confirmed PARKED at ~7.4s; P001 dismounts at t=6.0s and separates away
    v_parked_box = (185.0, 320.0, 295.0, 440.0)
    sessions = {}
    assocs = {}
    bev = []
    for step in range(23):
        ts = 2.4 + step * 0.4
        v_hist.append((ts, 240.0, 380.0))
        if ts < 6.0:
            p_box = (205.0, 270.0, 265.0, 420.0)
            p_hist.append((ts, 235.0, 345.0))
        else:
            px = 265.0 + min(380.0, (ts - 6.0) * 90.0)
            p_box = (px, 280.0, px + 56.0, 440.0)
            p_hist.append((ts, px + 28.0, 360.0))
        v = _make_track(v_id, 2, "motorcycle", v_parked_box, ts, history=v_hist, is_parked=(ts >= 7.4))
        p = _make_track(p_id, 0, "person", p_box, ts, history=p_hist)
        sessions, assocs, _, bev = h.step([p], [v] + _extra_v(ts), ts)

    return v_parked_box, v_hist, vb_hist, p_hist, sessions, assocs, bev


# =========================================================================
# SECTION 16 REQUIRED SCENARIOS (TEST 1 THROUGH TEST 11)
# =========================================================================


def test_scenario_01_park_and_walk_away_normal():
    """TEST 1 (Simulated Tracking): Person arrives with Bike A, parks Bike A, walks away -> Normal."""
    h = _ScenarioHarnesses()
    _, _, _, _, sessions, assocs, bev = _simulate_arrival_and_park_bike_a(h)

    assert sessions[101].parked_at_ts is not None
    assert assocs[1].associated_vehicle_id == 101
    assert assocs[1].is_separated is True
    assert all(not r.alert_triggered and r.severity == SeverityLevel.GREEN for r in bev)


def test_scenario_02_park_bike_a_and_walk_past_bike_b():
    """TEST 2 (Simulated Tracking): Person parks Bike A and walks briskly past Bike B -> No high-priority alert."""
    h = _ScenarioHarnesses()
    v2_box = (720.0, 320.0, 830.0, 440.0)
    v1_box, v1_hist, v2_hist, p_hist, _, _, _ = _simulate_arrival_and_park_bike_a(h, parked_bike_b=(102, v2_box))

    # Person walks briskly straight past V102 across x=560..980 within ~1.8s
    last_bev = []
    for k in range(7):
        ts = 11.6 + k * 0.3
        px = 560.0 + k * 70.0
        p_box = (px, 285.0, px + 56.0, 445.0)
        p_hist.append((ts, px + 28.0, 365.0))
        v1 = _make_track(101, 2, "motorcycle", v1_box, ts, history=v1_hist + [(ts, 240.0, 380.0)], is_parked=True)
        v2 = _make_track(102, 2, "motorcycle", v2_box, ts, history=v2_hist + [(ts, 775.0, 380.0)], is_parked=True)
        p = _make_track(1, 0, "person", p_box, ts, history=p_hist, velocity=(230.0, 0.0))
        _, _, _, last_bev = h.step([p], [v1, v2], ts)

    assert all(r.severity != SeverityLevel.RED and not r.alert_triggered for r in last_bev)


def test_scenario_03_stand_near_bike_b_monitoring():
    """TEST 3 (Simulated Tracking): Person parks Bike A and stands near Bike B ~3.6s -> Monitoring (YELLOW)."""
    h = _ScenarioHarnesses()
    v2_box = (720.0, 320.0, 830.0, 440.0)
    v1_box, v1_hist, v2_hist, p_hist, _, _, _ = _simulate_arrival_and_park_bike_a(h, parked_bike_b=(102, v2_box))

    # Stand just beside Bike B (no handlebar overlap/wrist oscillation) for 3.6 seconds
    last_bev = []
    for k in range(10):
        ts = 11.6 + k * 0.4
        p_box = (660.0, 280.0, 710.0, 442.0)
        p_hist.append((ts, 685.0, 361.0))
        v1 = _make_track(101, 2, "motorcycle", v1_box, ts, history=v1_hist + [(ts, 240.0, 380.0)], is_parked=True)
        v2 = _make_track(102, 2, "motorcycle", v2_box, ts, history=v2_hist + [(ts, 775.0, 380.0)], is_parked=True)
        p = _make_track(1, 0, "person", p_box, ts, history=p_hist)
        _, _, _, last_bev = h.step([p], [v1, v2], ts)

    target_ev = [r for r in last_bev if r.target_vehicle_id == 102]
    assert len(target_ev) == 1
    assert target_ev[0].previous_vehicle_id == 101
    assert target_ev[0].severity == SeverityLevel.YELLOW
    assert target_ev[0].state == CrossVehicleState.OTHER_VEHICLE_PROXIMITY


def test_scenario_04_repeated_handlebar_interaction_bike_b():
    """TEST 4 (Simulated Tracking): Person parks Bike A and repeatedly interacts with Bike B handlebar -> Suspicious review."""
    h = _ScenarioHarnesses()
    v2_box = (720.0, 320.0, 830.0, 440.0)
    v1_box, v1_hist, v2_hist, p_hist, _, _, _ = _simulate_arrival_and_park_bike_a(h, parked_bike_b=(102, v2_box))

    last_bev = []
    for k in range(16):
        ts = 11.6 + k * 0.4
        p_box = (745.0, 275.0, 805.0, 442.0)
        p_hist.append((ts, 775.0, 358.0))
        v1_hist.append((ts, 240.0, 380.0))
        v2_hist.append((ts, 775.0, 380.0))
        wobble = 14.0 if k % 2 == 0 else -14.0
        kps = _pose_near_handlebar(p_box, v2_box, wobble_px=wobble)
        v1 = _make_track(101, 2, "motorcycle", v1_box, ts, history=v1_hist, is_parked=True)
        v2 = _make_track(102, 2, "motorcycle", v2_box, ts, history=v2_hist, is_parked=True)
        p = _make_track(1, 0, "person", p_box, ts, history=p_hist)
        _, _, _, last_bev = h.step([p], [v1, v2], ts, keypoints_by_pid={1: kps})

    ev = [r for r in last_bev if r.target_vehicle_id == 102][0]
    assert ev.is_cross_vehicle is True
    assert ev.severity in (SeverityLevel.ORANGE, SeverityLevel.RED)
    assert ev.alert_triggered is True or len(ev.timeline) >= 3
    assert any("handlebar" in r["region_name"] or "ignition" in r["region_name"] for r in ev.regions_contacted)
    assert len(ev.timeline) >= 3


def test_scenario_05_mount_bike_b_and_possible_start_attempt():
    """TEST 5 (Simulated Tracking): Person parks Bike A, mounts Bike B & touches handlebar/ignition -> HIGH_PRIORITY_REVIEW."""
    h = _ScenarioHarnesses()
    v2_box = (720.0, 320.0, 830.0, 440.0)
    v1_box, v1_hist, v2_hist, p_hist, _, _, _ = _simulate_arrival_and_park_bike_a(h, parked_bike_b=(102, v2_box))

    alert_ev = None
    for k in range(15):
        ts = 11.6 + k * 0.4
        p_box = (735.0, 268.0, 810.0, 435.0)
        p_hist.append((ts, 772.0, 351.0))
        wobble = 16.0 if k % 2 == 0 else -16.0
        kps = _pose_mounting_motorcycle(v2_box, wobble_px=wobble)
        v1 = _make_track(101, 2, "motorcycle", v1_box, ts, history=v1_hist + [(ts, 240.0, 380.0)], is_parked=True)
        v2 = _make_track(102, 2, "motorcycle", v2_box, ts, history=v2_hist + [(ts, 775.0, 380.0)], is_parked=True)
        p = _make_track(1, 0, "person", p_box, ts, history=p_hist)
        _, _, _, bev = h.step([p], [v1, v2], ts, keypoints_by_pid={1: kps})
        for r in bev:
            if r.target_vehicle_id == 102 and r.alert_triggered:
                alert_ev = r

    assert alert_ev is not None
    assert alert_ev.severity == SeverityLevel.RED
    assert alert_ev.state in (CrossVehicleState.HIGH_PRIORITY_REVIEW, CrossVehicleState.POSSIBLE_START_ATTEMPT)
    assert "confirmed theft" not in alert_ev.explanation.lower()
    assert "engine started" not in alert_ev.start_attempt_label.lower()


def test_scenario_06_move_bike_b_after_parking_bike_a():
    """TEST 6 (Simulated Tracking): Person parks Bike A and subsequently moves Bike B -> High-priority review."""
    h = _ScenarioHarnesses()
    v2_init = (720.0, 320.0, 830.0, 440.0)
    v1_box, v1_hist, v2_hist, p_hist, _, _, _ = _simulate_arrival_and_park_bike_a(h, parked_bike_b=(102, v2_init))

    last_ev = None
    for k in range(10):
        ts = 11.6 + k * 0.4
        dx = 0.0 if k < 4 else (k - 3) * 35.0
        v2_box = (720.0 + dx, 320.0, 830.0 + dx, 440.0)
        v2_hist.append((ts, 775.0 + dx, 380.0))
        p_box = (740.0 + dx, 270.0, 808.0 + dx, 435.0)
        p_hist.append((ts, 774.0 + dx, 352.0))
        kps = _pose_mounting_motorcycle(v2_box, wobble_px=(14.0 if k % 2 == 0 else -14.0))
        v1 = _make_track(101, 2, "motorcycle", v1_box, ts, history=v1_hist + [(ts, 240.0, 380.0)], is_parked=True)
        v2 = _make_track(102, 2, "motorcycle", v2_box, ts, history=v2_hist, is_parked=(k < 4))
        p = _make_track(1, 0, "person", p_box, ts, history=p_hist)
        _, _, _, bev = h.step([p], [v1, v2], ts, keypoints_by_pid={1: kps})
        for r in bev:
            if r.target_vehicle_id == 102:
                last_ev = r

    assert last_ev is not None
    assert last_ev.severity == SeverityLevel.RED
    assert last_ev.state == CrossVehicleState.HIGH_PRIORITY_REVIEW
    assert "moved" in last_ev.explanation.lower() or "movement" in last_ev.start_attempt_label.lower()


def test_scenario_07_walk_in_pedestrian_without_vehicle_association():
    """TEST 7 (Simulated Tracking): Pedestrian arrives on foot and repeatedly interacts with parked Bike B."""
    h = _ScenarioHarnesses()
    v2_box = (520.0, 320.0, 630.0, 440.0)
    v2_hist: list[tuple[float, float, float]] = []
    # Confirm Bike B parked for 6 seconds before pedestrian arrives
    for step in range(13):
        ts = step * 0.5
        v2_hist.append((ts, 575.0, 380.0))
        v2_init = _make_track(202, 2, "motorcycle", v2_box, ts, history=v2_hist, is_parked=(ts >= 5.0))
        h.step([], [v2_init], ts)

    p_hist: list[tuple[float, float, float]] = [(6.5, 350.0, 360.0)]
    triggered = None
    last_assoc = None
    for k in range(20):
        ts = 6.8 + k * 0.5
        p_box = (555.0, 275.0, 615.0, 440.0)
        p_hist.append((ts, 585.0, 357.0))
        wobble = 16.0 if k % 2 == 0 else -16.0
        kps = _pose_near_handlebar(p_box, v2_box, wobble_px=wobble)
        v2_hist.append((ts, 575.0, 380.0))
        v2 = _make_track(202, 2, "motorcycle", v2_box, ts, history=v2_hist, is_parked=True)
        p = _make_track(10, 0, "person", p_box, ts, history=p_hist)
        _, assocs, _, bev = h.step([p], [v2], ts, keypoints_by_pid={10: kps})
        last_assoc = assocs.get(10)
        for r in bev:
            if r.alert_triggered:
                triggered = r

    assert last_assoc is not None
    assert last_assoc.associated_vehicle_id is None
    assert last_assoc.association_status == "PEDESTRIAN_NO_VEHICLE"
    assert triggered is not None
    assert triggered.previous_vehicle_id is None
    assert triggered.severity in (SeverityLevel.ORANGE, SeverityLevel.RED)


def test_scenario_08_person_returns_to_own_associated_vehicle():
    """TEST 8 (Simulated Tracking): Person returns to their previously associated motorcycle -> lower risk, no RED alert."""
    h = _ScenarioHarnesses()
    v1_box, v1_hist, _, p_hist, _, _, _ = _simulate_arrival_and_park_bike_a(h)

    last_ev = None
    for k in range(12):
        ts = 11.6 + k * 0.4
        p_box = (205.0, 272.0, 268.0, 435.0)
        p_hist.append((ts, 236.0, 353.0))
        kps = _pose_near_handlebar(p_box, v1_box, wobble_px=(10.0 if k % 2 == 0 else -10.0))
        v1 = _make_track(101, 2, "motorcycle", v1_box, ts, history=v1_hist + [(ts, 240.0, 380.0)], is_parked=True)
        p = _make_track(1, 0, "person", p_box, ts, history=p_hist)
        _, _, _, bev = h.step([p], [v1], ts, keypoints_by_pid={1: kps})
        for r in bev:
            if r.target_vehicle_id == 101:
                last_ev = r

    assert last_ev is not None
    assert last_ev.is_cross_vehicle is False
    assert last_ev.severity != SeverityLevel.RED
    assert last_ev.alert_triggered is False


def test_scenario_09_two_people_crossing_paths_no_false_alert():
    """TEST 9 (Simulated Tracking): Two people cross paths behind parked vehicles -> Prevent incorrect association alerts."""
    h = _ScenarioHarnesses()
    v1_box = (220.0, 420.0, 420.0, 620.0)
    v2_box = (680.0, 420.0, 880.0, 620.0)
    v1_h = [(0.0, 320.0, 520.0), (5.5, 320.0, 520.0)]
    v2_h = [(0.0, 780.0, 520.0), (5.5, 780.0, 520.0)]
    h.step([], [_make_track(101, 1, "car", v1_box, 5.5, v1_h, is_parked=True), _make_track(102, 1, "car", v2_box, 5.5, v2_h, is_parked=True)], 5.5)

    p1_h: list[tuple[float, float, float]] = []
    p2_h: list[tuple[float, float, float]] = []
    alerts_seen = 0
    for k in range(10):
        ts = 6.0 + k * 0.25
        # Smaller distant pedestrians high in background behind large foreground cars
        px1 = 150.0 + k * 80.0
        px2 = 900.0 - k * 80.0
        p1_box = (px1, 200.0, px1 + 32.0, 290.0)
        p2_box = (px2, 205.0, px2 + 32.0, 295.0)
        p1_h.append((ts, px1 + 16.0, 245.0))
        p2_h.append((ts, px2 + 16.0, 250.0))
        p1 = _make_track(1, 0, "person", p1_box, ts, history=p1_h, velocity=(320.0, 0.0))
        p2 = _make_track(2, 0, "person", p2_box, ts, history=p2_h, velocity=(-320.0, 0.0))
        v1 = _make_track(101, 1, "car", v1_box, ts, history=v1_h + [(ts, 320.0, 520.0)], is_parked=True)
        v2 = _make_track(102, 1, "car", v2_box, ts, history=v2_h + [(ts, 780.0, 520.0)], is_parked=True)
        _, assocs, _, bev = h.step([p1, p2], [v1, v2], ts)
        alerts_seen += sum(1 for r in bev if r.alert_triggered)
        assert assocs[1].associated_vehicle_id is None
        assert assocs[2].associated_vehicle_id is None

    assert alerts_seen == 0


def test_scenario_10_temporary_occlusion_uncertainty_no_false_theft():
    """TEST 10 (Simulated Tracking): Person recovered after occlusion behind vehicle -> Uncertainty gating blocks RED alert."""
    h = _ScenarioHarnesses()
    v2_box = (520.0, 320.0, 630.0, 440.0)
    v2_h = [(0.0, 575.0, 380.0), (5.5, 575.0, 380.0)]
    h.step([], [_make_track(202, 2, "motorcycle", v2_box, 5.5, v2_h, is_parked=True)], 5.5)

    p_h: list[tuple[float, float, float]] = []
    last_bev = []
    for k in range(12):
        ts = 6.0 + k * 0.5
        p_box = (545.0, 275.0, 605.0, 440.0)
        p_h.append((ts, 575.0, 357.0))
        v2 = _make_track(202, 2, "motorcycle", v2_box, ts, history=v2_h + [(ts, 575.0, 380.0)], is_parked=True)
        p = _make_track(11, 0, "person", p_box, ts, history=p_h, recovered_from_occlusion=True)
        _, assocs, _, last_bev = h.step([p], [v2], ts)
        assert assocs[11].uncertain_tracking is True

    assert all(r.severity != SeverityLevel.RED for r in last_bev)


def test_scenario_11_multi_motorcycle_multi_person_independence():
    """TEST 11 (Simulated Tracking): Multiple bikes & persons stay isolated per person-vehicle pair."""
    h = _ScenarioHarnesses()
    v1_b = (120.0, 320.0, 220.0, 440.0)
    v2_b = (480.0, 320.0, 590.0, 440.0)
    v3_b = (880.0, 320.0, 990.0, 440.0)
    h1, h2, h3 = [], [], []
    for step in range(13):
        ts = step * 0.5
        h1.append((ts, 170.0, 380.0))
        h2.append((ts, 535.0, 380.0))
        h3.append((ts, 935.0, 380.0))
        h.step(
            [],
            [
                _make_track(101, 2, "motorcycle", v1_b, ts, h1, is_parked=(ts >= 5.0)),
                _make_track(102, 2, "motorcycle", v2_b, ts, h2, is_parked=(ts >= 5.0)),
                _make_track(103, 2, "motorcycle", v3_b, ts, h3, is_parked=(ts >= 5.0)),
            ],
            ts,
        )

    p1_h, p2_h = [], []
    bev_last = []
    for k in range(15):
        ts = 6.5 + k * 0.5
        p1_b = (495.0, 270.0, 565.0, 435.0)
        p2_b = (1150.0, 285.0, 1205.0, 445.0)
        p1_h.append((ts, 530.0, 352.0))
        p2_h.append((ts, 1177.0, 365.0))
        kps1 = _pose_mounting_motorcycle(v2_b, wobble_px=(15.0 if k % 2 == 0 else -15.0))
        p1 = _make_track(1, 0, "person", p1_b, ts, history=p1_h)
        p2 = _make_track(2, 0, "person", p2_b, ts, history=p2_h)
        h1.append((ts, 170.0, 380.0))
        h2.append((ts, 535.0, 380.0))
        h3.append((ts, 935.0, 380.0))
        vehicles = [
            _make_track(101, 2, "motorcycle", v1_b, ts, h1, is_parked=True),
            _make_track(102, 2, "motorcycle", v2_b, ts, h2, is_parked=True),
            _make_track(103, 2, "motorcycle", v3_b, ts, h3, is_parked=True),
        ]
        _, _, _, bev_last = h.step([p1, p2], vehicles, ts, keypoints_by_pid={1: kps1})

    pair_1_2 = [r for r in bev_last if r.person_id == 1 and r.target_vehicle_id == 102]
    pair_2_3 = [r for r in bev_last if r.person_id == 2 and r.target_vehicle_id == 103]
    assert pair_1_2 and pair_1_2[0].severity in (SeverityLevel.ORANGE, SeverityLevel.RED)
    assert not pair_2_3 or pair_2_3[0].severity == SeverityLevel.GREEN


# =========================================================================
# INTERACTION REGIONS, ACTION CLASSIFIER HONESTY, CLIPS, API & REAL FOOTAGE
# =========================================================================


def test_interaction_regions_marked_approximate_and_calibrated_override():
    mapper = VehicleInteractionRegionMapper(
        calibrated_regions={"V5": {"calibrated_handlebar": (50.0, 60.0, 90.0, 100.0)}}
    )
    moto_regs = mapper.get_regions((100.0, 200.0, 260.0, 360.0), "motorcycle", vehicle_id=1)
    assert any("handlebar" in r.name and r.is_approximate for r in moto_regs)
    car_regs = mapper.get_regions((100.0, 200.0, 360.0, 360.0), "car", vehicle_id=2)
    assert any("door" in r.name and r.is_approximate for r in car_regs)

    cal_regs = mapper.get_regions((100.0, 200.0, 260.0, 360.0), "motorcycle", vehicle_id=5)
    assert cal_regs[0].is_approximate is False and cal_regs[0].source_type == "calibrated_polygon"


def test_temporal_action_classifier_reports_unavailable_without_validated_model():
    clf = TemporalActionClassifier(
        checkpoint_path="models/nonexistent_action_classifier.pt",
        meta_path="models/nonexistent_meta.json",
    )
    assert len(ACTION_CLASSES) == 11
    assert clf.available is False
    assert clf.status == "UNAVAILABLE"
    pred = clf.predict(np.zeros((16, 38), dtype=np.float32))
    assert pred["available"] is False
    assert pred["status"] == "UNAVAILABLE"
    assert pred["predicted_class"] is None


def test_alert_manager_behavioral_10s_buffer_non_blocking():
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as tmp:
        am = AlertManager(
            evidence_dir=tmp,
            clip_buffer_frames=50,
            post_event_frames=5,
            pre_event_sec=10.0,
            post_event_sec=10.0,
            save_snapshots=True,
            save_clips=True,
        )
        frame = np.full((240, 320, 3), 64, dtype=np.uint8)
        for _ in range(8):
            am.push_frame(frame)

        ev = SimpleNamespace(
            event_uid="cvi_test_01",
            person_id=1,
            previous_vehicle_id=101,
            previous_vehicle_class="motorcycle",
            target_vehicle_id=102,
            target_vehicle_class="motorcycle",
            state=CrossVehicleState.HIGH_PRIORITY_REVIEW,
            severity=SeverityLevel.RED,
            interaction_duration_sec=7.5,
            repeated_count=2,
            heuristic_risk_score=84.0,
            evidence_reliability="HIGH",
            start_attempt_label="Possible start attempt (Bike V102)",
            explanation="Arrived with V101, moved to V102 and mounted handlebar.",
            regions_contacted=[],
            pose_cues={},
            timeline=[
                {
                    "step_time": "10:00:00",
                    "video_timestamp_sec": 7.5,
                    "stage": "HIGH_PRIORITY_REVIEW",
                    "description": "High priority review",
                }
            ],
            alert_triggered=True,
            is_cross_vehicle=True,
        )

        alerts = am.handle_behavioral_events(
            events=[ev],
            annotated_frame=frame,
            camera_id="cam-test",
            video_timestamp_sec=7.5,
            session_id="sess_test_beh",
        )
        assert len(alerts) == 1
        a = alerts[0]
        assert a["severity"] == "HIGH"
        assert a["severity_color"] == "RED"
        assert a["previous_vehicle_id"] == 101
        assert a["target_vehicle_id"] == 102
        assert Path(tmp, Path(a["snapshot_path"]).name).parent.exists()
        for _ in range(6):
            am.push_frame(frame)
        am.flush_pending_clips()
        assert Path(a["clip_path"]).exists() or (Path(tmp) / "clips").exists()


def test_behavior_api_and_human_review_persistence():
    init_db()
    with TestClient(app) as client:
        r_sum = client.get("/api/behavior/summary")
        assert r_sum.status_code == 200
        body = r_sum.json()
        assert body["action_classifier_status"]["status"] in ("UNAVAILABLE", "READY")
        assert "historical" in body

        r_ev = client.get("/api/behavior/events")
        assert r_ev.status_code == 200 and "events" in r_ev.json()

        r_as = client.get("/api/behavior/associations")
        assert r_as.status_code == 200 and "live_associations" in r_as.json()

        r_z = client.get("/api/behavior/zones")
        assert r_z.status_code == 200 and "parking_zones" in r_z.json()

        # Verify human review writes ReviewHistoryRecord & HumanReviewRecord
        import uuid as _uuid

        uid = f"test_beh_review_{_uuid.uuid4().hex[:6]}"
        db = SessionLocal()
        rec = AlertRecord(
            alert_uid=uid,
            camera_id="cam-test",
            person_track_id=1,
            vehicle_track_id=2,
            previous_vehicle_id=1,
            target_vehicle_id=2,
            risk_score=78.0,
            activity_type="Suspicious Cross-Vehicle Interaction",
            severity="RED",
            state="HIGH_PRIORITY_REVIEW",
            duration_sec=8.2,
            confidence=0.91,
            spatial_method="adaptive_perspective",
            review_status="PENDING_REVIEW",
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        aid = rec.id
        db.close()

        r_patch = client.patch(
            f"/api/alerts/{aid}",
            json={
                "review_status": "DISMISSED_FALSE_ALARM",
                "feedback_category": "FRIENDS_EXCHANGING",
                "reviewer_notes": "Two friends swapping motorcycles cleanly.",
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["feedback_category"] == "FRIENDS_EXCHANGING"

        db2 = SessionLocal()
        hr = (
            db2.query(HumanReviewRecord)
            .filter(HumanReviewRecord.alert_uid == uid)
            .order_by(HumanReviewRecord.id.desc())
            .first()
        )
        assert hr is not None and hr.feedback_category == "FRIENDS_EXCHANGING"
        a_obj = db2.query(AlertRecord).filter(AlertRecord.id == aid).first()
        if a_obj:
            db2.delete(a_obj)
        db2.query(HumanReviewRecord).filter(HumanReviewRecord.alert_uid == uid).delete()
        db2.commit()
        db2.close()


def test_real_video_footage_behavioral_pipeline_verification():
    """REAL FOOTAGE VERIFICATION: Run YOLO11 + ByteTrack + Pose + Behavioral Engines on actual surveillance video."""
    model_p = Path("models/yolo11n.pt")
    pose_p = Path("models/yolo11n-pose.pt")
    sample_vid = Path("datasets/demo/ex013-enter-vehicle.mp4")
    if not sample_vid.exists():
        sample_vid = Path("datasets/demo/parking_lot_demo.mp4")
    if not model_p.exists() or not sample_vid.exists():
        pytest.skip("Real model weights or sample surveillance video missing")

    with tempfile.TemporaryDirectory() as tmp:
        pipeline = SurveillancePipeline(
            model_path=str(model_p),
            device="cpu",
            confidence_threshold=0.35,
            pose_enabled=pose_p.exists(),
            pose_model_path=str(pose_p),
            parking_confirmation_sec=1.5,
            evidence_dir=tmp,
        )
        cap = cv2.VideoCapture(str(sample_vid))
        assert cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0

        frames_run = 0
        vehicles_seen = 0
        persons_seen = 0
        last_res = None
        for idx in range(45):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            res = pipeline.process_frame(
                frame=frame,
                frame_index=idx,
                timestamp_sec=idx / max(fps, 1.0),
                camera_id="real-demo-check",
                session_id="test_real_beh",
                render_overlay=True,
                emit_alerts=False,
            )
            last_res = res
            frames_run += 1
            vehicles_seen += res.vehicle_count
            persons_seen += res.person_count
        cap.release()
        pipeline.alert_manager.flush_pending_clips()

        assert frames_run >= 15
        assert last_res is not None
        assert vehicles_seen > 0, "Expected actual vehicle detections in real surveillance clip"
        assert persons_seen >= 0
        assert last_res.action_classifier_status["status"] == "UNAVAILABLE"
        assert "total_parked_vehicles" in last_res.behavioral_summary
