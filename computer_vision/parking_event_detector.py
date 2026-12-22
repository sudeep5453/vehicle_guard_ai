"""Vehicle parking lifecycle detector supporting polygons, traffic stops & dismount detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from computer_vision.geometry import BBox, bbox_center, bbox_diagonal, compute_iou
from computer_vision.types import TrackedObject, VehicleLifecycleState


@dataclass
class VehicleSessionState:
    vehicle_id: int
    vehicle_class: str
    bbox: BBox
    state: VehicleLifecycleState = VehicleLifecycleState.ENTERING
    zone_name: str = "monitored_area"
    inside_parking_zone: bool = True
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    stationary_since_ts: float | None = None
    parked_at_ts: float | None = None
    departed_at_ts: float | None = None
    lost_at_ts: float | None = None
    parked_duration_sec: float = 0.0
    was_occupied: bool = False
    had_interaction: bool = False
    occupying_person_ids: set[int] = field(default_factory=set)
    prev_occupying_person_ids: set[int] = field(default_factory=set)
    recently_dismounted_persons: dict[int, float] = field(default_factory=dict)
    heading_vx: float = 0.0
    moved_after_parked: bool = False
    events_emitted: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_class": self.vehicle_class,
            "state": self.state.value,
            "zone_name": self.zone_name,
            "inside_parking_zone": self.inside_parking_zone,
            "first_seen_ts": round(self.first_seen_ts, 2),
            "last_seen_ts": round(self.last_seen_ts, 2),
            "parked_at_ts": round(self.parked_at_ts, 2) if self.parked_at_ts is not None else None,
            "parked_duration_sec": round(self.parked_duration_sec, 1),
            "was_occupied": self.was_occupied,
            "had_interaction": self.had_interaction,
            "moved_after_parked": self.moved_after_parked,
            "occupying_person_ids": sorted(self.occupying_person_ids),
            "bbox": [round(float(v), 1) for v in self.bbox],
        }


class ParkingEventDetector:
    """Tracks full vehicle lifecycle: ENTERING -> MOVING -> STOPPING -> PARKED -> DEPARTING -> LOST."""

    def __init__(
        self,
        parking_confirmation_sec: float = 5.0,
        max_displacement_ratio: float = 0.14,
        moving_exit_ratio: float = 0.24,
        lost_timeout_sec: float = 2.0,
        parking_zones: list[dict[str, Any]] | None = None,
    ) -> None:
        self.parking_confirmation_sec = max(1.0, float(parking_confirmation_sec))
        self.max_displacement_ratio = float(max_displacement_ratio)
        self.moving_exit_ratio = float(moving_exit_ratio)
        self.lost_timeout_sec = max(0.5, float(lost_timeout_sec))
        self.parking_zones: list[dict[str, Any]] = parking_zones or []
        self._sessions: dict[int, VehicleSessionState] = {}

    def reset(self) -> None:
        self._sessions.clear()

    def set_config(
        self,
        parking_confirmation_sec: float | None = None,
        parking_zones: list[dict[str, Any]] | None = None,
    ) -> None:
        if parking_confirmation_sec is not None:
            self.parking_confirmation_sec = max(1.0, float(parking_confirmation_sec))
        if parking_zones is not None:
            self.parking_zones = parking_zones

    def _check_parking_zone(self, bbox: BBox, frame_shape: tuple[int, int] | None) -> tuple[bool, str]:
        if not self.parking_zones:
            return True, "monitored_area"
        cx, cy = bbox_center(bbox)
        fh, fw = frame_shape if frame_shape else (720, 1280)
        for idx, z in enumerate(self.parking_zones):
            pts = z.get("polygon") or []
            if len(pts) < 3:
                continue
            arr = np.asarray(pts, dtype=np.float32)
            # Support normalized [0..1] polygons automatically
            if float(arr.max()) <= 1.05:
                arr[:, 0] *= float(max(1, fw))
                arr[:, 1] *= float(max(1, fh))
            contour = arr.reshape((-1, 1, 2)).astype(np.int32)
            if cv2.pointPolygonTest(contour, (float(cx), float(cy)), False) >= 0:
                return True, str(z.get("name") or f"zone_{idx + 1}")
        return False, "outside_parking_zone"

    def _detect_occupants(self, vehicle: TrackedObject, persons: list[TrackedObject]) -> set[int]:
        occ: set[int] = set()
        vx1, vy1, vx2, vy2 = vehicle.bbox
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        for p in persons:
            iou = compute_iou(p.bbox, vehicle.bbox)
            pcx, pcy = bbox_center(p.bbox)
            inside_hor = (vx1 - 0.10 * vw) <= pcx <= (vx2 + 0.10 * vw)
            if vehicle.class_name in ("motorcycle", "bicycle"):
                # Rider overlaps or sits on upper half of two-wheeler
                if (iou >= 0.14 or (inside_hor and (vy1 - 0.50 * vh) <= pcy <= (vy1 + 0.75 * vh))):
                    occ.add(p.track_id)
            else:
                if iou >= 0.20 and inside_hor:
                    occ.add(p.track_id)
        return occ

    def update(
        self,
        vehicles: list[TrackedObject],
        persons: list[TrackedObject],
        timestamp_sec: float,
        interacting_vehicle_ids: set[int] | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> dict[int, VehicleSessionState]:
        interacting_ids = interacting_vehicle_ids or set()
        seen_ids: set[int] = set()

        for v in vehicles:
            seen_ids.add(v.track_id)
            in_zone, zone_name = self._check_parking_zone(v.bbox, frame_shape)
            sess = self._sessions.get(v.track_id)
            if sess is None:
                sess = VehicleSessionState(
                    vehicle_id=v.track_id,
                    vehicle_class=v.class_name,
                    bbox=v.bbox,
                    zone_name=zone_name,
                    inside_parking_zone=in_zone,
                    first_seen_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                )
                sess.events_emitted.append(
                    {"ts": timestamp_sec, "stage": "VEHICLE_ENTERING", "text": f"Vehicle V{v.track_id:03d} ({v.class_name}) entered monitored area"}
                )
                self._sessions[v.track_id] = sess

            sess.bbox = v.bbox
            sess.vehicle_class = v.class_name
            sess.zone_name = zone_name
            sess.inside_parking_zone = in_zone
            sess.last_seen_ts = timestamp_sec
            sess.lost_at_ts = None

            if abs(v.velocity[0]) > 2.0:
                sess.heading_vx = float(v.velocity[0])

            # Check low-displacement window over tracking history
            diag = max(24.0, bbox_diagonal(v.bbox))
            cutoff = timestamp_sec - max(1.0, self.parking_confirmation_sec)
            pts = [pt for pt in v.history if pt[0] >= cutoff] if v.history else []
            if len(pts) >= 2:
                net_disp = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
                xs = [p[1] for p in pts]
                ys = [p[2] for p in pts]
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                excursion = max(math.hypot(x - mx, y - my) for x, y in zip(xs, ys))
                disp_ratio = net_disp / diag
                exc_ratio = excursion / diag
                obs_age = max(timestamp_sec - sess.first_seen_ts, pts[-1][0] - pts[0][0])
            else:
                disp_ratio = 0.0
                exc_ratio = 0.0
                obs_age = 0.0

            is_low_motion = (
                len(pts) >= 2
                and disp_ratio <= self.max_displacement_ratio
                and exc_ratio <= self.max_displacement_ratio
            )
            is_fast_moving = disp_ratio > self.moving_exit_ratio or exc_ratio > self.moving_exit_ratio

            # Detect riders/occupants & dismounts cleanly
            occ_now = self._detect_occupants(v, persons)
            departed_occ = sess.prev_occupying_person_ids - occ_now
            for pid in departed_occ:
                sess.recently_dismounted_persons[pid] = timestamp_sec
                action_word = "dismounted from" if v.class_name in ("motorcycle", "bicycle") else "exited"
                sess.events_emitted.append(
                    {"ts": timestamp_sec, "stage": "DISMOUNT_OR_EXIT", "person_id": pid, "text": f"P{pid:03d} {action_word} V{v.track_id:03d}"}
                )
            sess.prev_occupying_person_ids = set(occ_now)
            sess.occupying_person_ids = occ_now
            if occ_now:
                sess.was_occupied = True

            if v.track_id in interacting_ids:
                sess.had_interaction = True

            # Vehicle lifecycle state transitions
            previously_parked = sess.parked_at_ts is not None

            if previously_parked and is_fast_moving:
                sess.state = VehicleLifecycleState.DEPARTING
                if sess.departed_at_ts is None:
                    sess.departed_at_ts = timestamp_sec
                    sess.moved_after_parked = True
                    sess.events_emitted.append(
                        {"ts": timestamp_sec, "stage": "VEHICLE_MOVING", "text": f"Previously parked V{v.track_id:03d} started moving"}
                    )
                sess.stationary_since_ts = None
                sess.parked_duration_sec = 0.0
                v.is_parked = False
                v.movement_status = "moving"
                v.parked_duration_sec = 0.0
            elif is_low_motion and in_zone:
                if sess.stationary_since_ts is None:
                    sess.stationary_since_ts = pts[0][0] if pts else timestamp_sec
                stat_dur = max(0.0, timestamp_sec - sess.stationary_since_ts)

                if stat_dur >= self.parking_confirmation_sec:
                    if sess.parked_at_ts is None:
                        sess.parked_at_ts = timestamp_sec
                        sess.events_emitted.append(
                            {"ts": timestamp_sec, "stage": "VEHICLE_PARKED", "text": f"V{v.track_id:03d} ({v.class_name}) confirmed parked"}
                        )
                    sess.departed_at_ts = None
                    sess.parked_duration_sec = max(stat_dur, timestamp_sec - sess.parked_at_ts)
                    v.is_parked = True
                    v.movement_status = "stationary"
                    v.parked_duration_sec = sess.parked_duration_sec

                    if v.track_id in interacting_ids:
                        sess.state = VehicleLifecycleState.INTERACTION
                    elif occ_now:
                        sess.state = VehicleLifecycleState.OCCUPIED
                    else:
                        sess.state = VehicleLifecycleState.PARKED
                else:
                    # Stopped < confirmation window -> traffic stop / parking arrival, not confirmed PARKED yet
                    sess.state = VehicleLifecycleState.OCCUPIED if occ_now else VehicleLifecycleState.STOPPING
                    v.is_parked = False
                    v.movement_status = "stationary"
                    v.parked_duration_sec = 0.0
            elif previously_parked and len(pts) < 2 and in_zone:
                # Sparse tracker history frame on an already-parked vehicle -> keep PARKED until real movement
                sess.parked_duration_sec = max(sess.parked_duration_sec, timestamp_sec - (sess.parked_at_ts or timestamp_sec))
                v.is_parked = True
                v.movement_status = "stationary"
                v.parked_duration_sec = sess.parked_duration_sec
                sess.state = VehicleLifecycleState.INTERACTION if v.track_id in interacting_ids else (
                    VehicleLifecycleState.OCCUPIED if occ_now else VehicleLifecycleState.PARKED
                )
            else:
                sess.stationary_since_ts = None
                if obs_age < 0.8:
                    sess.state = VehicleLifecycleState.ENTERING
                else:
                    sess.state = VehicleLifecycleState.MOVING
                v.is_parked = False
                v.movement_status = "moving"
                v.parked_duration_sec = 0.0

        # Mark missing vehicles LOST cleanly (retain recent history briefly for context)
        for vid in list(self._sessions.keys()):
            if vid not in seen_ids:
                sess = self._sessions[vid]
                gap = timestamp_sec - sess.last_seen_ts
                if gap >= self.lost_timeout_sec:
                    if sess.state != VehicleLifecycleState.LOST:
                        sess.state = VehicleLifecycleState.LOST
                        sess.lost_at_ts = timestamp_sec
                    if gap > 60.0:
                        self._sessions.pop(vid, None)

        return self._sessions

    def drain_new_events(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sess in self._sessions.values():
            if sess.events_emitted:
                out.extend(sess.events_emitted)
                sess.events_emitted.clear()
        return out
