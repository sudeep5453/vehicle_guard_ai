"""Evidence-gated detector for observable possible vehicle start or movement attempts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from computer_vision.interaction_regions import RegionContactMatch
from computer_vision.parking_event_detector import VehicleSessionState
from computer_vision.pose_analyzer import TemporalPoseCues
from computer_vision.types import TrackedObject, VehicleLifecycleState


@dataclass
class StartAttemptAssessment:
    person_id: int
    vehicle_id: int
    vehicle_class: str
    label: str
    is_possible_start_attempt: bool
    is_ignition_area_interaction: bool
    vehicle_moved_after_interaction: bool
    mounting_detected: bool
    door_entry_detected: bool
    confidence: float
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "vehicle_id": self.vehicle_id,
            "vehicle_class": self.vehicle_class,
            "label": self.label,
            "is_possible_start_attempt": self.is_possible_start_attempt,
            "is_ignition_area_interaction": self.is_ignition_area_interaction,
            "vehicle_moved_after_interaction": self.vehicle_moved_after_interaction,
            "mounting_detected": self.mounting_detected,
            "door_entry_detected": self.door_entry_detected,
            "confidence": round(self.confidence, 3),
            "signals": list(self.signals),
        }


@dataclass
class _PairAttemptMemory:
    mount_frames: int = 0
    handlebar_frames: int = 0
    ignition_frames: int = 0
    door_frames: int = 0
    agitation_hits: int = 0
    first_interaction_ts: float | None = None
    last_interaction_ts: float | None = None


class StartAttemptDetector:
    """Evaluates observable motorcycle mounting/handlebar/ignition & car entry/door sequences.

    Ethical & Measurement Guardrails:
    - Standard CCTV cannot verify ignition combustion: NEVER emits 'Engine Started' unless an
      explicit external authorized telemetry sensor flag is passed (`authorized_sensor_started=True`).
    - NEVER claims confirmed theft from vision cues alone.
    """

    def __init__(self) -> None:
        self._mem: dict[tuple[int, int], _PairAttemptMemory] = {}

    def reset(self) -> None:
        self._mem.clear()

    def evaluate(
        self,
        person: TrackedObject,
        vehicle: TrackedObject,
        vehicle_session: VehicleSessionState | None,
        pose_cues: TemporalPoseCues | None,
        region_matches: list[RegionContactMatch],
        interaction_duration_sec: float,
        is_cross_vehicle: bool,
        timestamp_sec: float,
        authorized_sensor_started: bool = False,
    ) -> StartAttemptAssessment:
        key = (person.track_id, vehicle.track_id)
        mem = self._mem.get(key)
        if mem is None:
            mem = _PairAttemptMemory()
            self._mem[key] = mem

        if interaction_duration_sec > 0.0:
            if mem.first_interaction_ts is None:
                mem.first_interaction_ts = timestamp_sec
            mem.last_interaction_ts = timestamp_sec

        region_names = [r.region_name.lower() for r in region_matches]
        is_moto = vehicle.class_name in ("motorcycle", "bicycle")
        signals: list[str] = []

        if any("handlebar" in n for n in region_names):
            mem.handlebar_frames += 1
            signals.append("handlebar_region_contact")
        if any("ignition" in n for n in region_names):
            mem.ignition_frames += 1
            signals.append("ignition_region_contact")
        if any("door" in n or "window" in n for n in region_names):
            mem.door_frames += 1
            signals.append("door_window_region_contact")

        mounting_detected = False
        door_entry_detected = False
        if pose_cues and pose_cues.pose_reliable:
            if pose_cues.mounting_or_sitting:
                mem.mount_frames += 1
                mounting_detected = True
                signals.append("mounting_posture_observed")
            if pose_cues.repeated_hand_movement:
                mem.agitation_hits += 1
                signals.append("repeated_hand_movement")
            if pose_cues.bending_toward_vehicle:
                signals.append("bending_posture")
            if pose_cues.reaching_toward_vehicle:
                signals.append("reaching_to_vehicle")

        if vehicle_session and person.track_id in vehicle_session.occupying_person_ids:
            if is_moto:
                mem.mount_frames += 1
                mounting_detected = True
                signals.append("seat_occupancy_overlap")
            else:
                door_entry_detected = True
                signals.append("cabin_entry_overlap")

        moved_after_interaction = bool(
            vehicle_session
            and vehicle_session.moved_after_parked
            and mem.last_interaction_ts is not None
            and (timestamp_sec - mem.last_interaction_ts) <= 6.0
        )
        if moved_after_interaction:
            signals.append("vehicle_moved_after_interaction")

        ignition_area = mem.ignition_frames >= 2 or (mem.handlebar_frames >= 3 and mem.agitation_hits >= 1)
        if is_moto:
            possible_start = (
                (mem.mount_frames >= 2 and (mem.handlebar_frames >= 2 or mem.agitation_hits >= 1))
                or (ignition_area and interaction_duration_sec >= 4.0)
                or (moved_after_interaction and interaction_duration_sec >= 1.5)
            )
        else:
            possible_start = (
                (door_entry_detected and (mem.door_frames >= 2 or mem.agitation_hits >= 1))
                or moved_after_interaction
            )

        # Select strictly evidence-supported label (never claim Engine Started unless sensor confirms)
        if authorized_sensor_started:
            label = "Vehicle movement / telemetry start observed"
        elif moved_after_interaction:
            label = "Vehicle movement after interaction"
        elif possible_start:
            label = "Possible start attempt"
        elif ignition_area:
            label = "Possible ignition-area interaction"
        elif is_cross_vehicle and (mem.handlebar_frames >= 1 or mem.door_frames >= 1 or interaction_duration_sec >= 2.0):
            label = "Suspicious cross-vehicle activity"
        else:
            label = "Vehicle interaction observed"

        evidence_count = len(set(signals))
        conf = min(0.95, 0.30 + 0.12 * evidence_count + min(0.20, interaction_duration_sec * 0.02))

        return StartAttemptAssessment(
            person_id=person.track_id,
            vehicle_id=vehicle.track_id,
            vehicle_class=vehicle.class_name,
            label=label,
            is_possible_start_attempt=possible_start,
            is_ignition_area_interaction=ignition_area,
            vehicle_moved_after_interaction=moved_after_interaction,
            mounting_detected=mounting_detected,
            door_entry_detected=door_entry_detected,
            confidence=conf,
            signals=sorted(set(signals)),
        )
