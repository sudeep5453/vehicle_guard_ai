"""Temporal and spatial person-vehicle association engine (contextual only, no ownership claims)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from computer_vision.geometry import (
    BBox,
    bbox_center,
    bbox_diagonal,
    compute_iou,
    point_to_box_footprint_distance,
)
from computer_vision.parking_event_detector import VehicleSessionState
from computer_vision.types import TrackedObject, VehicleLifecycleState


@dataclass
class PersonVehicleAssociation:
    person_id: int
    associated_vehicle_id: int | None
    vehicle_class: str | None
    association_status: str  # OBSERVED_ARRIVAL | PASSENGER_OR_SHARED | UNCERTAIN | PEDESTRIAN_NO_VEHICLE
    arrival_timestamp: float | None = None
    parking_timestamp: float | None = None
    association_confidence: float = 0.0
    last_interaction_timestamp: float = 0.0
    separated_since_ts: float | None = None
    is_separated: bool = False
    current_position: tuple[float, float] = (0.0, 0.0)
    evidence: list[str] = field(default_factory=list)
    expiration_time: float = 0.0
    uncertain_tracking: bool = False
    is_passenger_or_shared: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "associated_vehicle_id": self.associated_vehicle_id,
            "vehicle_class": self.vehicle_class,
            "association_status": self.association_status,
            "arrival_timestamp": round(self.arrival_timestamp, 2) if self.arrival_timestamp is not None else None,
            "parking_timestamp": round(self.parking_timestamp, 2) if self.parking_timestamp is not None else None,
            "association_confidence": round(self.association_confidence, 3),
            "last_interaction_timestamp": round(self.last_interaction_timestamp, 2),
            "is_separated": self.is_separated,
            "current_position": [round(self.current_position[0], 1), round(self.current_position[1], 1)],
            "evidence": list(self.evidence),
            "expiration_time": round(self.expiration_time, 2),
            "uncertain_tracking": self.uncertain_tracking,
        }


class PersonVehicleAssociationEngine:
    """Maintains observed contextual links between tracked persons and vehicles.

    Notes & Guardrails:
    - Never infers legal ownership, identity, or criminal intent.
    - Supports multi-occupant vehicles, passengers, shared vehicles, and walk-in pedestrians.
    - Never uses facial recognition or biometric features.
    """

    def __init__(
        self,
        person_separation_sec: float = 2.0,
        association_ttl_sec: float = 300.0,
        separation_dist_ratio: float = 1.6,
        depth_diff_max: float = 0.20,
    ) -> None:
        self.person_separation_sec = max(0.5, float(person_separation_sec))
        self.association_ttl_sec = max(30.0, float(association_ttl_sec))
        self.separation_dist_ratio = float(separation_dist_ratio)
        self.depth_diff_max = float(depth_diff_max)
        self._associations: dict[int, PersonVehicleAssociation] = {}
        self._pair_co_arrival_scores: dict[tuple[int, int], float] = {}
        self._vehicle_occupant_order: dict[int, list[int]] = {}

    def reset(self) -> None:
        self._associations.clear()
        self._pair_co_arrival_scores.clear()
        self._vehicle_occupant_order.clear()

    def set_config(self, person_separation_sec: float | None = None) -> None:
        if person_separation_sec is not None:
            self.person_separation_sec = max(0.5, float(person_separation_sec))

    def _velocity_similarity(self, p: TrackedObject, v: TrackedObject) -> float:
        p_speed = math.hypot(*p.velocity)
        v_speed = math.hypot(*v.velocity)
        if p_speed < 4.0 and v_speed < 4.0:
            return 0.4
        if p_speed < 2.0 or v_speed < 2.0:
            return 0.0
        dot = p.velocity[0] * v.velocity[0] + p.velocity[1] * v.velocity[1]
        cos = dot / (p_speed * v_speed)
        speed_ratio = min(p_speed, v_speed) / max(p_speed, v_speed)
        return max(0.0, cos) * speed_ratio

    def update(
        self,
        persons: list[TrackedObject],
        vehicles: list[TrackedObject],
        vehicle_sessions: dict[int, VehicleSessionState],
        timestamp_sec: float,
    ) -> dict[int, PersonVehicleAssociation]:
        vehicles_by_id = {v.track_id: v for v in vehicles}

        # Expire stale associations well past TTL
        for pid in [
            k for k, a in self._associations.items() if timestamp_sec > a.expiration_time and k not in {p.track_id for p in persons}
        ]:
            self._associations.pop(pid, None)

        for p in persons:
            pcx, pcy = bbox_center(p.bbox)
            assoc = self._associations.get(p.track_id)
            if assoc is None:
                assoc = PersonVehicleAssociation(
                    person_id=p.track_id,
                    associated_vehicle_id=None,
                    vehicle_class=None,
                    association_status="PEDESTRIAN_NO_VEHICLE",
                    current_position=(pcx, pcy),
                    expiration_time=timestamp_sec + self.association_ttl_sec,
                    uncertain_tracking=p.recovered_from_occlusion,
                )
                self._associations[p.track_id] = assoc

            assoc.current_position = (pcx, pcy)
            if p.recovered_from_occlusion:
                assoc.uncertain_tracking = True

            # Evaluate candidate arrival / occupancy scores against active vehicles
            for v in vehicles:
                sess = vehicle_sessions.get(v.track_id)
                iou = compute_iou(p.bbox, v.bbox)
                v_diag = max(30.0, bbox_diagonal(v.bbox))
                foot_dist = point_to_box_footprint_distance((pcx, p.bbox[3]), v.bbox)
                near_thresh = v_diag * 0.90

                # Depth consistency check when available
                depth_ok = True
                if p.relative_depth is not None and v.relative_depth is not None:
                    depth_ok = abs(p.relative_depth - v.relative_depth) <= self.depth_diff_max

                if not depth_ok:
                    continue

                vel_sim = self._velocity_similarity(p, v)
                dismount_recent = bool(sess and p.track_id in sess.recently_dismounted_persons and (timestamp_sec - sess.recently_dismounted_persons[p.track_id]) <= 8.0)

                score_inc = 0.0
                cues_hit: list[str] = []
                key = (p.track_id, v.track_id)
                prior_score = self._pair_co_arrival_scores.get(key, 0.0)
                vehicle_already_parked = bool(
                    sess and sess.parked_at_ts is not None and timestamp_sec > (sess.parked_at_ts + 0.5)
                )

                if sess and sess.state in (VehicleLifecycleState.ENTERING, VehicleLifecycleState.MOVING, VehicleLifecycleState.STOPPING):
                    if iou >= 0.14 and vel_sim >= 0.35:
                        score_inc += 0.45
                        cues_hit.append("co_moving_arrival")
                    elif foot_dist <= near_thresh and vel_sim >= 0.45:
                        score_inc += 0.25
                        cues_hit.append("synchronized_motion")

                # Do NOT retroactively credit walk-in pedestrians interacting with an ALREADY-PARKED vehicle
                if not vehicle_already_parked or prior_score >= 0.25:
                    if iou >= 0.18 or (sess and p.track_id in sess.occupying_person_ids):
                        score_inc += 0.40
                        cues_hit.append("riding_or_occupant_overlap")

                    if dismount_recent:
                        score_inc += 0.55
                        cues_hit.append("dismount_or_exit_observed")

                if score_inc > 0.0:
                    new_score = min(1.0, self._pair_co_arrival_scores.get(key, 0.0) + score_inc * 0.35)
                    self._pair_co_arrival_scores[key] = new_score

                    # Establish association when sufficient co-arrival / dismount evidence exists
                    if new_score >= 0.50 and assoc.associated_vehicle_id is None:
                        order_list = self._vehicle_occupant_order.setdefault(v.track_id, [])
                        if p.track_id not in order_list:
                            order_list.append(p.track_id)
                        is_secondary = len(order_list) > 1
                        assoc.associated_vehicle_id = v.track_id
                        assoc.vehicle_class = v.class_name
                        assoc.arrival_timestamp = sess.first_seen_ts if sess else p.first_seen_ts
                        assoc.parking_timestamp = sess.parked_at_ts if sess else None
                        assoc.association_confidence = round(max(0.55, new_score), 3)
                        assoc.last_interaction_timestamp = timestamp_sec
                        assoc.expiration_time = timestamp_sec + self.association_ttl_sec
                        assoc.is_passenger_or_shared = is_secondary
                        assoc.association_status = (
                            "UNCERTAIN"
                            if assoc.uncertain_tracking
                            else ("PASSENGER_OR_SHARED" if is_secondary else "OBSERVED_ARRIVAL")
                        )
                        for c in cues_hit:
                            if c not in assoc.evidence:
                                assoc.evidence.append(c)
                    elif assoc.associated_vehicle_id == v.track_id:
                        assoc.association_confidence = max(assoc.association_confidence, round(new_score, 3))
                        assoc.last_interaction_timestamp = timestamp_sec
                        assoc.expiration_time = timestamp_sec + self.association_ttl_sec
                        for c in cues_hit:
                            if c not in assoc.evidence:
                                assoc.evidence.append(c)

            # Update separation / parking confirmation state for existing association
            if assoc.associated_vehicle_id is not None:
                v_obj = vehicles_by_id.get(assoc.associated_vehicle_id)
                sess_a = vehicle_sessions.get(assoc.associated_vehicle_id)
                if sess_a and sess_a.parked_at_ts is not None and assoc.parking_timestamp is None:
                    assoc.parking_timestamp = sess_a.parked_at_ts

                if v_obj is not None:
                    v_diag = max(30.0, bbox_diagonal(v_obj.bbox))
                    dist = point_to_box_footprint_distance((pcx, p.bbox[3]), v_obj.bbox)
                    iou = compute_iou(p.bbox, v_obj.bbox)
                    away = dist > v_diag * self.separation_dist_ratio and iou < 0.05
                    if away:
                        if assoc.separated_since_ts is None:
                            assoc.separated_since_ts = timestamp_sec
                        if (timestamp_sec - assoc.separated_since_ts) >= self.person_separation_sec:
                            assoc.is_separated = True
                    else:
                        assoc.separated_since_ts = None
                        if iou >= 0.15 or dist <= v_diag * 0.6:
                            assoc.last_interaction_timestamp = timestamp_sec
                            assoc.is_separated = False
                elif sess_a is not None:
                    # Original vehicle tracked in session memory even if temporarily occluded
                    assoc.is_separated = True

        return self._associations
