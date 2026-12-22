"""End-to-end SurveillancePipeline orchestrating detection, tracking, spatial modes, activity, and alerts."""

from __future__ import annotations

import time
from typing import Any, Callable

import cv2
import numpy as np

from computer_vision.action_recognition import TemporalActionClassifier
from computer_vision.activity_detector import ActivityDetector
from computer_vision.adaptive_perspective import AdaptivePerspectiveAnalyzer
from computer_vision.alert_manager import AlertManager
from computer_vision.cross_vehicle_interaction import (
    CrossVehicleInteractionEngine,
    CrossVehicleInteractionResult,
)
from computer_vision.depth_estimation import MonocularDepthEstimator
from computer_vision.depth_verification import DepthVerificationAnalyzer
from computer_vision.detector import YOLO11Detector
from computer_vision.fixed_distance import FixedDistanceAnalyzer
from computer_vision.geometry import bbox_center, ground_contact_point
from computer_vision.parked_vehicle import ParkedVehicleDetector
from computer_vision.parking_event_detector import ParkingEventDetector, VehicleSessionState
from computer_vision.person_vehicle_association import (
    PersonVehicleAssociation,
    PersonVehicleAssociationEngine,
)
from computer_vision.pose_analyzer import YOLO11PoseAnalyzer
from computer_vision.tracker import SurveillanceTracker
from computer_vision.types import (
    SEVERITY_COLORS_BGR,
    STATE_COLORS_BGR,
    ActivityState,
    ActivityStatus,
    CrossVehicleState,
    FrameResult,
    SeverityLevel,
    SpatialMethod,
    SpatialProximityResult,
    TrackedObject,
    VehicleLifecycleState,
)


def _worst_state(a: ActivityState, b: ActivityState) -> ActivityState:
    order = {
        ActivityState.NORMAL: 0,
        ActivityState.RESOLVED: 0,
        ActivityState.PROXIMITY: 1,
        ActivityState.LOITERING: 2,
        ActivityState.INTERACTION_REVIEW: 3,
        ActivityState.ALERT: 4,
    }
    return a if order.get(a, 0) >= order.get(b, 0) else b


class SurveillancePipeline:
    """Complete computer vision surveillance pipeline with selectable & comparison spatial modes."""

    def __init__(
        self,
        model_path: str = "models/yolo11n.pt",
        custom_model_path: str | None = "models/best.pt",
        use_custom_if_available: bool = False,
        device: str = "auto",
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.50,
        imgsz: int = 640,
        tracking_enabled: bool = True,
        spatial_mode: str = SpatialMethod.ADAPTIVE_PERSPECTIVE.value,
        fixed_distance_px: float = 120.0,
        adaptive_distance_ratio: float = 0.95,
        depth_model_id: str = "Intel/dpt-large",
        depth_interval_frames: int = 5,
        depth_diff_threshold: float = 0.18,
        proximity_warning_sec: float = 3.0,
        loitering_warning_sec: float = 10.0,
        extended_interaction_sec: float = 20.0,
        alert_cooldown_sec: float = 30.0,
        parked_window_sec: float = 5.0,
        parking_confirmation_sec: float = 5.0,
        person_separation_sec: float = 2.0,
        other_vehicle_proximity_sec: float = 3.0,
        continuous_interaction_sec: float = 5.0,
        repeated_interaction_window_sec: float = 15.0,
        pose_enabled: bool = True,
        pose_model_path: str = "models/yolo11n-pose.pt",
        pose_min_confidence: float = 0.35,
        pre_event_sec: float = 10.0,
        post_event_sec: float = 10.0,
        post_event_frames: int = 150,
        evidence_dir: str = "evidence",
        on_alert_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.spatial_mode = SpatialMethod(spatial_mode)
        self.tracking_enabled = bool(tracking_enabled)
        self.detector = YOLO11Detector(
            model_path=model_path,
            custom_model_path=custom_model_path,
            use_custom_if_available=use_custom_if_available,
            device=device,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
        )
        self.tracker = SurveillanceTracker()
        eff_park_sec = max(1.0, float(parking_confirmation_sec or parked_window_sec))
        self.parked_detector = ParkedVehicleDetector(parked_window_sec=eff_park_sec)
        self.parking_event_detector = ParkingEventDetector(parking_confirmation_sec=eff_park_sec)
        self.association_engine = PersonVehicleAssociationEngine(
            person_separation_sec=person_separation_sec,
        )
        self.pose_analyzer = YOLO11PoseAnalyzer(
            model_path=pose_model_path,
            device=device,
            min_kp_confidence=pose_min_confidence,
            enabled=pose_enabled,
        )
        self.action_classifier = TemporalActionClassifier(device=self.detector.device)
        self.cross_vehicle_engine = CrossVehicleInteractionEngine(
            other_vehicle_proximity_sec=other_vehicle_proximity_sec,
            continuous_interaction_sec=continuous_interaction_sec,
            repeated_interaction_window_sec=repeated_interaction_window_sec,
            loitering_warning_sec=loitering_warning_sec,
            extended_interaction_sec=extended_interaction_sec,
            alert_cooldown_sec=alert_cooldown_sec,
        )

        self.fixed_analyzer = FixedDistanceAnalyzer(distance_threshold_px=fixed_distance_px)
        self.adaptive_analyzer = AdaptivePerspectiveAnalyzer(
            adaptive_distance_ratio=adaptive_distance_ratio
        )
        self.depth_estimator = MonocularDepthEstimator(
            model_id=depth_model_id,
            device=device,
            inference_interval=depth_interval_frames,
        )
        self.depth_analyzer = DepthVerificationAnalyzer(
            adaptive_analyzer=self.adaptive_analyzer,
            depth_estimator=self.depth_estimator,
            depth_diff_threshold=depth_diff_threshold,
        )

        self.activity_detector = ActivityDetector(
            proximity_warning_sec=proximity_warning_sec,
            loitering_warning_sec=loitering_warning_sec,
            extended_interaction_sec=extended_interaction_sec,
            alert_cooldown_sec=alert_cooldown_sec,
        )
        self.alert_manager = AlertManager(
            evidence_dir=evidence_dir,
            clip_buffer_frames=max(15, int(pre_event_sec * 15)),
            post_event_frames=post_event_frames,
            pre_event_sec=pre_event_sec,
            post_event_sec=post_event_sec,
            on_alert_callback=on_alert_callback,
        )

        self._fps_ema: float = 0.0
        self._last_interacting_vids: set[int] = set()

    def reset_state(self) -> None:
        self.tracker.reset()
        self.parked_detector.reset()
        self.parking_event_detector.reset()
        self.association_engine.reset()
        self.pose_analyzer.reset()
        self.cross_vehicle_engine.reset()
        self.activity_detector.reset()
        self.alert_manager.reset_buffer()
        self.depth_estimator.invalidate_cache()
        self._last_interacting_vids.clear()
        self._fps_ema = 0.0

    def configure(self, **kwargs: Any) -> None:
        if "spatial_mode" in kwargs and kwargs["spatial_mode"]:
            self.spatial_mode = SpatialMethod(kwargs["spatial_mode"])
        if "tracking_enabled" in kwargs and kwargs["tracking_enabled"] is not None:
            self.tracking_enabled = bool(kwargs["tracking_enabled"])
        if "confidence_threshold" in kwargs and kwargs["confidence_threshold"] is not None:
            self.detector.set_thresholds(confidence=kwargs["confidence_threshold"])
        if "iou_threshold" in kwargs and kwargs["iou_threshold"] is not None:
            self.detector.set_thresholds(iou=kwargs["iou_threshold"])
        if "imgsz" in kwargs and kwargs["imgsz"] is not None:
            self.detector.set_thresholds(imgsz=kwargs["imgsz"])
        if "device" in kwargs and kwargs["device"]:
            dev = self.detector.switch_device(kwargs["device"])
            self.depth_estimator.device = dev
            self.pose_analyzer.device = dev
        if "fixed_distance_px" in kwargs and kwargs["fixed_distance_px"] is not None:
            self.fixed_analyzer.distance_threshold_px = float(kwargs["fixed_distance_px"])
        if "adaptive_distance_ratio" in kwargs and kwargs["adaptive_distance_ratio"] is not None:
            self.adaptive_analyzer.adaptive_distance_ratio = float(kwargs["adaptive_distance_ratio"])
        if "depth_diff_threshold" in kwargs and kwargs["depth_diff_threshold"] is not None:
            self.depth_analyzer.depth_diff_threshold = float(kwargs["depth_diff_threshold"])
        if "depth_interval_frames" in kwargs and kwargs["depth_interval_frames"] is not None:
            self.depth_estimator.inference_interval = max(1, int(kwargs["depth_interval_frames"]))
        if "parking_confirmation_sec" in kwargs and kwargs["parking_confirmation_sec"] is not None:
            val = max(1.0, float(kwargs["parking_confirmation_sec"]))
            self.parked_detector.parked_window_sec = val
            self.parking_event_detector.set_config(parking_confirmation_sec=val)
        elif "parked_window_sec" in kwargs and kwargs["parked_window_sec"] is not None:
            val = max(1.0, float(kwargs["parked_window_sec"]))
            self.parked_detector.parked_window_sec = val
            self.parking_event_detector.set_config(parking_confirmation_sec=val)
        if "parking_zones" in kwargs and kwargs["parking_zones"] is not None:
            self.parking_event_detector.set_config(parking_zones=kwargs["parking_zones"])
        if "person_separation_sec" in kwargs and kwargs["person_separation_sec"] is not None:
            self.association_engine.set_config(person_separation_sec=kwargs["person_separation_sec"])
        if "pose_enabled" in kwargs and kwargs["pose_enabled"] is not None:
            self.pose_analyzer.enabled = bool(kwargs["pose_enabled"])
        if "pose_min_confidence" in kwargs and kwargs["pose_min_confidence"] is not None:
            self.pose_analyzer.min_kp_confidence = float(kwargs["pose_min_confidence"])
        if "pre_event_sec" in kwargs or "post_event_sec" in kwargs:
            self.alert_manager.configure_clip_window(
                pre_event_sec=kwargs.get("pre_event_sec"),
                post_event_sec=kwargs.get("post_event_sec"),
            )
        self.cross_vehicle_engine.set_config(
            other_vehicle_proximity_sec=kwargs.get("other_vehicle_proximity_sec"),
            continuous_interaction_sec=kwargs.get("continuous_interaction_sec"),
            repeated_interaction_window_sec=kwargs.get("repeated_interaction_window_sec"),
            loitering_warning_sec=kwargs.get("loitering_warning_sec"),
            extended_interaction_sec=kwargs.get("extended_interaction_sec"),
            alert_cooldown_sec=kwargs.get("alert_cooldown_sec"),
        )
        self.activity_detector.update_thresholds(
            proximity_warning_sec=kwargs.get("proximity_warning_sec"),
            loitering_warning_sec=kwargs.get("loitering_warning_sec"),
            extended_interaction_sec=kwargs.get("extended_interaction_sec"),
            alert_cooldown_sec=kwargs.get("alert_cooldown_sec"),
        )

    def _draw_overlay(
        self,
        frame: np.ndarray,
        tracks: list[TrackedObject],
        proximities: list[SpatialProximityResult],
        activities: list[ActivityStatus],
        fps: float,
        mode_label: str,
        depth_colormap: np.ndarray | None = None,
        show_depth_overlay: bool = False,
        show_boxes: bool = True,
        show_track_ids: bool = True,
        show_association_lines: bool = True,
        show_behavior_overlays: bool = True,
        vehicle_sessions: dict[int, VehicleSessionState] | None = None,
        associations: dict[int, PersonVehicleAssociation] | None = None,
        behavioral_events: list[CrossVehicleInteractionResult] | None = None,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        if show_depth_overlay and depth_colormap is not None:
            canvas = cv2.addWeighted(canvas, 0.55, depth_colormap, 0.45, 0)

        track_states: dict[int, ActivityState] = {t.track_id: ActivityState.NORMAL for t in tracks}
        track_labels: dict[int, str] = {}
        tracks_by_id = {t.track_id: t for t in tracks}

        for act in activities:
            track_states[act.person_id] = _worst_state(track_states.get(act.person_id, ActivityState.NORMAL), act.state)
            track_states[act.vehicle_id] = _worst_state(track_states.get(act.vehicle_id, ActivityState.NORMAL), act.state)
            if act.state not in (ActivityState.NORMAL, ActivityState.RESOLVED):
                track_labels[act.person_id] = f"{act.state.value} {act.duration_sec:.1f}s"

        beh_by_person: dict[int, CrossVehicleInteractionResult] = {}
        beh_by_vehicle: dict[int, CrossVehicleInteractionResult] = {}
        for ev in behavioral_events or []:
            cur_p = beh_by_person.get(ev.person_id)
            if cur_p is None or ev.heuristic_risk_score > cur_p.heuristic_risk_score:
                beh_by_person[ev.person_id] = ev
            cur_v = beh_by_vehicle.get(ev.target_vehicle_id)
            if cur_v is None or ev.heuristic_risk_score > cur_v.heuristic_risk_score:
                beh_by_vehicle[ev.target_vehicle_id] = ev

        # Section 11 Association Lines & Behavioral Proximity Lines
        if show_boxes and show_association_lines:
            # Green line = previously associated vehicle
            for assoc in (associations or {}).values():
                if assoc.associated_vehicle_id is None:
                    continue
                p_trk = tracks_by_id.get(assoc.person_id)
                v_trk = tracks_by_id.get(assoc.associated_vehicle_id)
                if p_trk is not None and v_trk is not None:
                    p_pt = tuple(int(round(c)) for c in bbox_center(p_trk.bbox))
                    v_pt = tuple(int(round(c)) for c in bbox_center(v_trk.bbox))
                    cv2.line(canvas, p_pt, v_pt, (80, 220, 80), 2, cv2.LINE_AA)

            # Behavioral target lines: Yellow = Proximity, Orange = Physical Interaction, Red = High Priority
            for ev in behavioral_events or []:
                if ev.state in (CrossVehicleState.NORMAL, CrossVehicleState.ASSOCIATED_VEHICLE_PARKED, CrossVehicleState.PERSON_SEPARATED, CrossVehicleState.RESOLVED):
                    continue
                p_trk = tracks_by_id.get(ev.person_id)
                v_trk = tracks_by_id.get(ev.target_vehicle_id)
                if p_trk is None or v_trk is None:
                    continue
                p_pt = tuple(int(round(c)) for c in ground_contact_point(p_trk.bbox))
                v_pt = tuple(int(round(c)) for c in ground_contact_point(v_trk.bbox))
                if ev.severity == SeverityLevel.RED or ev.state in (CrossVehicleState.HIGH_PRIORITY_REVIEW, CrossVehicleState.VEHICLE_MOVEMENT_DETECTED):
                    lcol = (35, 35, 255)
                elif ev.severity == SeverityLevel.ORANGE or ev.state in (CrossVehicleState.PHYSICAL_INTERACTION, CrossVehicleState.POSSIBLE_START_ATTEMPT):
                    lcol = (0, 140, 255)
                else:
                    lcol = (0, 215, 255)
                cv2.line(canvas, p_pt, v_pt, lcol, 3, cv2.LINE_AA)

        if show_boxes:
            for prox in proximities:
                p = tracks_by_id.get(prox.person_id)
                v = tracks_by_id.get(prox.vehicle_id)
                if p is None or v is None:
                    continue
                if prox.rejected_by_depth or prox.rejected_by_perspective:
                    p_pt = tuple(int(round(c)) for c in ground_contact_point(p.bbox))
                    v_pt = tuple(int(round(c)) for c in ground_contact_point(v.bbox))
                    cv2.line(canvas, p_pt, v_pt, (200, 200, 90), 1, cv2.LINE_AA)

            for trk in tracks:
                x1, y1, x2, y2 = (int(round(c)) for c in trk.bbox)
                id_prefix = f"P{trk.track_id:03d}" if trk.is_person else f"V{trk.track_id:03d}"

                if trk.is_person and show_behavior_overlays and trk.track_id in beh_by_person:
                    ev = beh_by_person[trk.track_id]
                    color = SEVERITY_COLORS_BGR.get(ev.severity, (80, 200, 80))
                    thickness = 3 if ev.severity == SeverityLevel.RED else 2
                    if ev.state in (CrossVehicleState.PHYSICAL_INTERACTION, CrossVehicleState.POSSIBLE_START_ATTEMPT, CrossVehicleState.HIGH_PRIORITY_REVIEW, CrossVehicleState.VEHICLE_MOVEMENT_DETECTED):
                        action_tag = "Interacting"
                    elif ev.state == CrossVehicleState.OTHER_VEHICLE_PROXIMITY:
                        action_tag = "Near Vehicle"
                    else:
                        action_tag = "Walking"
                    if show_track_ids:
                        tag_parts = [f"{id_prefix} | {action_tag} ({ev.severity.value} {ev.interaction_duration_sec:.1f}s, {trk.confidence:.2f})"]
                    else:
                        tag_parts = [f"Person | {action_tag}"]
                elif trk.is_vehicle and show_behavior_overlays and vehicle_sessions and trk.track_id in vehicle_sessions:
                    vsess = vehicle_sessions[trk.track_id]
                    bev = beh_by_vehicle.get(trk.track_id)
                    if bev and bev.severity in (SeverityLevel.RED, SeverityLevel.ORANGE):
                        color = SEVERITY_COLORS_BGR[bev.severity]
                        thickness = 3 if bev.severity == SeverityLevel.RED else 2
                        v_state_label = "Interaction"
                    else:
                        state = track_states.get(trk.track_id, ActivityState.NORMAL)
                        color = STATE_COLORS_BGR.get(state, STATE_COLORS_BGR[ActivityState.NORMAL])
                        thickness = 2
                        v_state_label = vsess.state.value.title()
                    cls_label = trk.class_name.capitalize()
                    if show_track_ids:
                        tag_parts = [f"{id_prefix} | {cls_label} | {v_state_label} ({trk.confidence:.2f})"]
                    else:
                        tag_parts = [f"{cls_label} | {v_state_label}"]
                else:
                    state = track_states.get(trk.track_id, ActivityState.NORMAL)
                    color = STATE_COLORS_BGR.get(state, STATE_COLORS_BGR[ActivityState.NORMAL])
                    thickness = 3 if state in (ActivityState.INTERACTION_REVIEW, ActivityState.ALERT) else 2
                    tag_parts = [f"{id_prefix} {trk.class_name} {trk.confidence:.2f}" if show_track_ids else f"{trk.class_name} {trk.confidence:.2f}"]
                    if trk.is_vehicle and trk.is_parked:
                        tag_parts.append("[PARKED]")
                    if trk.track_id in track_labels:
                        tag_parts.append(f"| {track_labels[trk.track_id]}")

                if trk.relative_depth is not None:
                    tag_parts.append(f"d={trk.relative_depth:.2f}")

                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
                label = " ".join(tag_parts)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                ty = max(th + 8, y1)
                cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
                cv2.putText(
                    canvas,
                    label,
                    (x1 + 4, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (15, 15, 15),
                    1,
                    cv2.LINE_AA,
                )

        # HUD header bar
        person_count = sum(1 for t in tracks if t.is_person)
        vehicle_count = sum(1 for t in tracks if t.is_vehicle)
        parked_count = sum(1 for t in tracks if t.is_vehicle and t.is_parked)

        hud_h = 34
        overlay_top = canvas.copy()
        cv2.rectangle(overlay_top, (0, 0), (w, hud_h), (12, 18, 30), -1)
        canvas = cv2.addWeighted(overlay_top, 0.78, canvas, 0.22, 0)

        hud_text = (
            f"VEHICLE GUARD AI | Mode: {mode_label} | FPS: {fps:.1f} | "
            f"Persons: {person_count} | Vehicles: {vehicle_count} (Parked: {parked_count})"
        )
        cv2.putText(
            canvas,
            hud_text,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 248, 255),
            1,
            cv2.LINE_AA,
        )

        # Alert banner if any review-worthy alert active
        severe = [
            a
            for a in activities
            if a.state in (ActivityState.INTERACTION_REVIEW, ActivityState.ALERT)
        ]
        if severe:
            banner = f"REVIEW REQUIRED: {severe[0].activity_type} (P{severe[0].person_id} <-> V{severe[0].vehicle_id}, {severe[0].duration_sec:.1f}s)"
            cv2.rectangle(canvas, (0, hud_h), (w, hud_h + 28), (35, 35, 210), -1)
            cv2.putText(
                canvas,
                banner,
                (12, hud_h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas

    def _draw_comparison_panel(
        self,
        frame: np.ndarray,
        tracks: list[TrackedObject],
        comp: dict[str, list[SpatialProximityResult]],
        fps: float,
    ) -> np.ndarray:
        """Render 2x2 side-by-side comparison grid: Fixed 2D, Adaptive, Depth, and Raw/Stats."""
        h, w = frame.shape[:2]
        half_w, half_h = max(320, w // 2), max(180, h // 2)

        def make_tile(title: str, results: list[SpatialProximityResult], accent: tuple[int, int, int]) -> np.ndarray:
            tile = frame.copy()
            tracks_by_id = {t.track_id: t for t in tracks}
            prox_count = 0
            rej_count = 0
            for t in tracks:
                x1, y1, x2, y2 = (int(round(c)) for c in t.bbox)
                cv2.rectangle(tile, (x1, y1), (x2, y2), (160, 180, 200), 2)
                cv2.putText(tile, t.label_tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            for r in results:
                p = tracks_by_id.get(r.person_id)
                v = tracks_by_id.get(r.vehicle_id)
                if not p or not v:
                    continue
                p_pt = tuple(int(round(c)) for c in ground_contact_point(p.bbox))
                v_pt = tuple(int(round(c)) for c in ground_contact_point(v.bbox))
                if r.is_proximate:
                    prox_count += 1
                    cv2.line(tile, p_pt, v_pt, (0, 215, 255), 3)
                    cv2.rectangle(tile, (int(p.bbox[0]), int(p.bbox[1])), (int(p.bbox[2]), int(p.bbox[3])), (0, 140, 255), 3)
                elif r.rejected_by_depth or r.rejected_by_perspective:
                    rej_count += 1
                    cv2.line(tile, p_pt, v_pt, (255, 200, 60), 1)

            tile = cv2.resize(tile, (half_w, half_h))
            cv2.rectangle(tile, (0, 0), (half_w, 30), (15, 20, 35), -1)
            cv2.putText(
                tile,
                f"{title} | Alerts: {prox_count} | Filtered: {rej_count}",
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                accent,
                1,
                cv2.LINE_AA,
            )
            return tile

        t_fixed = make_tile("Method A: Fixed 2D", comp.get(SpatialMethod.FIXED_2D.value, []), (100, 180, 255))
        t_adapt = make_tile("Method B: Adaptive Persp.", comp.get(SpatialMethod.ADAPTIVE_PERSPECTIVE.value, []), (80, 235, 160))
        t_depth = make_tile("Method C: 3D Depth Verif.", comp.get(SpatialMethod.DEPTH_VERIFICATION.value, []), (255, 230, 80))

        # Fourth quadrant: summary scorecard
        panel = np.zeros((half_h, half_w, 3), dtype=np.uint8)
        panel[:] = (16, 22, 34)
        lines = [
            ("SIDE-BY-SIDE SPATIAL COMPARISON", (0, 230, 255)),
            (f"Pipeline FPS: {fps:.1f}", (235, 240, 250)),
            (f"Fixed 2D Proximate: {sum(1 for r in comp.get('fixed_2d', []) if r.is_proximate)}", (140, 200, 255)),
            (f"Adaptive Proximate: {sum(1 for r in comp.get('adaptive_perspective', []) if r.is_proximate)}", (120, 240, 180)),
            (f"Depth Verif. Proximate: {sum(1 for r in comp.get('depth_verification', []) if r.is_proximate)}", (255, 230, 100)),
            (f"False Alerts Filtered (Persp): {sum(1 for r in comp.get('adaptive_perspective', []) if r.rejected_by_perspective)}", (200, 200, 200)),
            (f"False Alerts Filtered (Depth): {sum(1 for r in comp.get('depth_verification', []) if r.rejected_by_depth)}", (200, 200, 200)),
        ]
        y_off = 36
        for text, col in lines:
            cv2.putText(panel, text, (16, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
            y_off += 32

        top_row = np.hstack([t_fixed, t_adapt])
        bot_row = np.hstack([t_depth, panel])
        return np.vstack([top_row, bot_row])

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        camera_id: str = "cam-01",
        session_id: str | None = None,
        mode_override: str | None = None,
        show_depth_overlay: bool = False,
        show_boxes: bool = True,
        show_track_ids: bool = True,
        show_association_lines: bool = True,
        show_behavior_overlays: bool = True,
        render_overlay: bool = True,
        emit_alerts: bool = True,
        override_keypoints: dict[int, dict[str, tuple[float, float, float]]] | None = None,
    ) -> FrameResult:
        t0 = time.perf_counter()
        active_mode = SpatialMethod(mode_override) if mode_override else self.spatial_mode
        h, w = frame.shape[:2]

        # 1. Detect objects with YOLO11
        detections = self.detector.detect(frame)

        # 2. Track objects (ByteTrack + StrongSORT/OC-SORT-inspired layer)
        if self.tracking_enabled:
            tracks = self.tracker.update(detections, timestamp_sec=timestamp_sec, frame=frame)
        else:
            tracks = [
                TrackedObject(
                    track_id=i + 1,
                    class_id=d.class_id,
                    class_name=d.class_name,
                    bbox=d.bbox,
                    confidence=d.confidence,
                    first_seen_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                    visible_duration_sec=0.0,
                )
                for i, d in enumerate(detections)
            ]
        persons = [t for t in tracks if t.is_person]
        vehicles = [t for t in tracks if t.is_vehicle]

        # 3. Vehicle Parking Lifecycle Detection (includes ENTERING->MOVING->STOPPING->PARKED->DEPARTING->LOST & dismounts)
        vehicle_sessions = self.parking_event_detector.update(
            vehicles=vehicles,
            persons=persons,
            timestamp_sec=timestamp_sec,
            interacting_vehicle_ids=self._last_interacting_vids,
            frame_shape=(h, w),
        )
        tracks_by_id = {t.track_id: t for t in tracks}

        # 4. Monocular depth estimation when required or explicitly requested (graceful fallback)
        depth_map: np.ndarray | None = None
        depth_colormap: np.ndarray | None = None
        depth_latency_ms = 0.0
        depth_fallback_reason: str | None = None
        needs_depth = (
            active_mode in (SpatialMethod.DEPTH_VERIFICATION, SpatialMethod.COMPARISON)
            or show_depth_overlay
        )
        if needs_depth:
            try:
                depth_map, depth_colormap, depth_latency_ms, _ = self.depth_estimator.estimate_depth_map(
                    frame, frame_index=frame_index
                )
            except Exception as exc:
                depth_fallback_reason = (
                    f"Depth estimation unavailable ({type(exc).__name__}); using Adaptive Perspective fallback"
                )
                depth_map = None
                depth_colormap = None

        # 5. Spatial proximity evaluation
        comparisons: dict[str, list[SpatialProximityResult]] = {}
        if active_mode == SpatialMethod.FIXED_2D:
            proximities = self.fixed_analyzer.evaluate_frame(persons, vehicles)
        elif active_mode == SpatialMethod.ADAPTIVE_PERSPECTIVE:
            proximities = self.adaptive_analyzer.evaluate_frame(persons, vehicles, frame_height=h)
        elif active_mode == SpatialMethod.DEPTH_VERIFICATION:
            proximities = self.depth_analyzer.evaluate_frame(
                persons, vehicles, depth_map=depth_map, frame_height=h
            )
        else:
            comp_fixed = self.fixed_analyzer.evaluate_frame(persons, vehicles)
            comp_adapt = self.adaptive_analyzer.evaluate_frame(persons, vehicles, frame_height=h)
            comp_depth = self.depth_analyzer.evaluate_frame(
                persons, vehicles, depth_map=depth_map, frame_height=h
            )
            comparisons = {
                SpatialMethod.FIXED_2D.value: comp_fixed,
                SpatialMethod.ADAPTIVE_PERSPECTIVE.value: comp_adapt,
                SpatialMethod.DEPTH_VERIFICATION.value: comp_depth,
            }
            proximities = comp_depth

        # 5b. Selective YOLO11-Pose & Person-Vehicle Association + Cross-Vehicle Behavioral Engine
        pose_snapshots = self.pose_analyzer.extract_selective(
            frame_bgr=frame,
            persons=persons,
            vehicles=vehicles,
            timestamp_sec=timestamp_sec,
            override_keypoints=override_keypoints,
        )
        associations = self.association_engine.update(
            persons=persons,
            vehicles=vehicles,
            vehicle_sessions=vehicle_sessions,
            timestamp_sec=timestamp_sec,
        )
        behavioral_events = self.cross_vehicle_engine.evaluate(
            proximities=proximities,
            tracks_by_id=tracks_by_id,
            vehicle_sessions=vehicle_sessions,
            associations=associations,
            pose_analyzer=self.pose_analyzer,
            pose_snapshots=pose_snapshots,
            timestamp_sec=timestamp_sec,
        )
        self._last_interacting_vids = {
            ev.target_vehicle_id
            for ev in behavioral_events
            if ev.state
            in (
                CrossVehicleState.OTHER_VEHICLE_PROXIMITY,
                CrossVehicleState.PHYSICAL_INTERACTION,
                CrossVehicleState.POSSIBLE_START_ATTEMPT,
                CrossVehicleState.VEHICLE_MOVEMENT_DETECTED,
                CrossVehicleState.HIGH_PRIORITY_REVIEW,
            )
        }

        # 6. Temporal suspicious activity detection (legacy compatibility)
        activities = self.activity_detector.update(
            proximities=proximities,
            tracks_by_id=tracks_by_id,
            timestamp_sec=timestamp_sec,
        )

        # FPS calculation (total pipeline throughput)
        total_dt = max(time.perf_counter() - t0, 1e-4)
        inst_fps = 1.0 / total_dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

        # 7. Render overlays
        annotated = None
        if render_overlay or emit_alerts:
            if active_mode == SpatialMethod.COMPARISON and comparisons:
                annotated = self._draw_comparison_panel(frame, tracks, comparisons, fps=self._fps_ema)
            else:
                annotated = self._draw_overlay(
                    frame=frame,
                    tracks=tracks,
                    proximities=proximities,
                    activities=activities,
                    fps=self._fps_ema,
                    mode_label=active_mode.value,
                    depth_colormap=depth_colormap,
                    show_depth_overlay=show_depth_overlay,
                    show_boxes=show_boxes,
                    show_track_ids=show_track_ids,
                    show_association_lines=show_association_lines,
                    show_behavior_overlays=show_behavior_overlays,
                    vehicle_sessions=vehicle_sessions,
                    associations=associations,
                    behavioral_events=behavioral_events,
                )

        # 8. Immediate alert emission & compressed pre/post evidence buffering
        alerts_generated: list[dict[str, Any]] = []
        if emit_alerts and annotated is not None:
            beh_alerts = self.alert_manager.handle_behavioral_events(
                events=behavioral_events,
                annotated_frame=annotated,
                camera_id=camera_id,
                video_timestamp_sec=timestamp_sec,
                session_id=session_id,
            )
            alerts_generated.extend(beh_alerts)

            v_classes = {v.track_id: v.class_name for v in vehicles}
            act_alerts = self.alert_manager.handle_activities(
                statuses=activities,
                annotated_frame=annotated,
                camera_id=camera_id,
                video_timestamp_sec=timestamp_sec,
                session_id=session_id,
                vehicle_classes_by_id=v_classes,
                skip_buffer_push=True,
            )
            alerts_generated.extend(act_alerts)

        class_counts = {"car": 0, "motorcycle": 0, "truck": 0, "bus": 0, "bicycle": 0}
        for v in vehicles:
            if v.class_name in class_counts:
                class_counts[v.class_name] += 1
        parked_count = sum(1 for v in vehicles if v.is_parked)
        moving_count = max(0, len(vehicles) - parked_count)

        assoc_dicts = [a.to_dict() for a in associations.values()]
        beh_dicts = [ev.to_dict() for ev in behavioral_events]
        sess_dicts = [vs.to_dict() for vs in vehicle_sessions.values() if vs.state != VehicleLifecycleState.LOST]
        behavioral_summary = {
            "total_parked_vehicles": parked_count,
            "currently_visible_persons": len(persons),
            "observed_associations": sum(1 for a in associations.values() if a.associated_vehicle_id is not None),
            "active_cross_vehicle_interactions": sum(
                1
                for ev in behavioral_events
                if ev.is_cross_vehicle
                and ev.state
                not in (
                    CrossVehicleState.NORMAL,
                    CrossVehicleState.ASSOCIATED_VEHICLE_PARKED,
                    CrossVehicleState.PERSON_SEPARATED,
                    CrossVehicleState.RESOLVED,
                )
            ),
            "possible_start_attempts": sum(
                1 for ev in behavioral_events if ev.state == CrossVehicleState.POSSIBLE_START_ATTEMPT or "start attempt" in ev.start_attempt_label.lower()
            ),
            "suspicious_interactions": sum(
                1 for ev in behavioral_events if ev.severity in (SeverityLevel.ORANGE, SeverityLevel.RED)
            ),
            "high_priority_alerts": sum(
                1 for ev in behavioral_events if ev.severity == SeverityLevel.RED
            ),
        }

        return FrameResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            fps=round(self._fps_ema, 2),
            inference_ms=round(self.detector.last_inference_ms, 2),
            person_count=len(persons),
            vehicle_count=len(vehicles),
            parked_vehicle_count=parked_count,
            moving_vehicle_count=moving_count,
            unique_vehicle_count=(
                self.tracker.unique_vehicle_count if self.tracking_enabled else len(vehicles)
            ),
            unique_person_count=(
                self.tracker.unique_person_count if self.tracking_enabled else len(persons)
            ),
            class_counts=class_counts,
            tracks=tracks,
            proximities=proximities,
            activities=activities,
            alerts_generated=alerts_generated,
            method_comparisons=comparisons,
            depth_available=depth_map is not None,
            depth_latency_ms=round(depth_latency_ms, 2),
            depth_fallback_reason=depth_fallback_reason,
            frame_width=w,
            frame_height=h,
            behavioral_summary=behavioral_summary,
            associations=assoc_dicts,
            behavioral_events=beh_dicts,
            parking_sessions=sess_dicts,
            pose_status={
                "enabled": self.pose_analyzer.enabled,
                "model_available": self.pose_analyzer.model_available,
                "inference_ms": round(self.pose_analyzer.last_inference_ms, 2),
                "persons_analyzed": len(pose_snapshots),
            },
            action_classifier_status=self.action_classifier.get_status(),
            annotated_frame=annotated,
            depth_colormap=depth_colormap,
        )

    def release(self) -> None:
        self.detector.release()
        self.depth_estimator.release()
