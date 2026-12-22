"""Cross-vehicle & pedestrian suspicious interaction state machine with dynamic timelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from computer_vision.interaction_regions import RegionContactMatch, VehicleInteractionRegionMapper
from computer_vision.parking_event_detector import VehicleSessionState
from computer_vision.person_vehicle_association import PersonVehicleAssociation
from computer_vision.pose_analyzer import PersonPoseSnapshot, TemporalPoseCues, YOLO11PoseAnalyzer
from computer_vision.risk_assessment import RiskAssessmentEngine, RiskAssessmentResult
from computer_vision.start_attempt_detector import StartAttemptAssessment, StartAttemptDetector
from computer_vision.types import (
    CrossVehicleState,
    SeverityLevel,
    SpatialProximityResult,
    TrackedObject,
    VehicleLifecycleState,
)


@dataclass
class CrossVehicleInteractionResult:
    event_uid: str
    person_id: int
    previous_vehicle_id: int | None
    previous_vehicle_class: str | None
    target_vehicle_id: int
    target_vehicle_class: str
    state: CrossVehicleState
    severity: SeverityLevel
    interaction_duration_sec: float
    repeated_count: int
    heuristic_risk_score: float
    evidence_reliability: str
    start_attempt_label: str
    explanation: str
    regions_contacted: list[dict[str, Any]]
    pose_cues: dict[str, Any]
    timeline: list[dict[str, Any]]
    alert_triggered: bool = False
    is_cross_vehicle: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_uid": self.event_uid,
            "person_id": self.person_id,
            "previous_vehicle_id": self.previous_vehicle_id,
            "previous_vehicle_class": self.previous_vehicle_class,
            "target_vehicle_id": self.target_vehicle_id,
            "target_vehicle_class": self.target_vehicle_class,
            "state": self.state.value,
            "severity": self.severity.value,
            "interaction_duration_sec": round(self.interaction_duration_sec, 1),
            "repeated_count": self.repeated_count,
            "heuristic_risk_score": round(self.heuristic_risk_score, 1),
            "evidence_reliability": self.evidence_reliability,
            "start_attempt_label": self.start_attempt_label,
            "explanation": self.explanation,
            "regions_contacted": self.regions_contacted,
            "pose_cues": self.pose_cues,
            "timeline": self.timeline,
            "alert_triggered": self.alert_triggered,
            "is_cross_vehicle": self.is_cross_vehicle,
        }


@dataclass
class _InteractionPairMemory:
    event_uid: str
    person_id: int
    target_vehicle_id: int
    state: CrossVehicleState = CrossVehicleState.NORMAL
    prox_start_ts: float | None = None
    last_prox_ts: float | None = None
    phys_start_ts: float | None = None
    approach_timestamps: list[float] = field(default_factory=list)
    currently_proximate: bool = False
    last_alert_ts: float = -1e9
    was_elevated: bool = False
    timeline: list[dict[str, Any]] = field(default_factory=list)
    recorded_stages: set[str] = field(default_factory=set)


class CrossVehicleInteractionEngine:
    """Monitors person <-> parked vehicle behavioral sequences (both cross-vehicle and walk-in)."""

    def __init__(
        self,
        other_vehicle_proximity_sec: float = 3.0,
        continuous_interaction_sec: float = 5.0,
        repeated_interaction_window_sec: float = 15.0,
        loitering_warning_sec: float = 10.0,
        extended_interaction_sec: float = 20.0,
        alert_cooldown_sec: float = 30.0,
        departure_reset_sec: float = 2.5,
    ) -> None:
        self.other_vehicle_proximity_sec = float(other_vehicle_proximity_sec)
        self.continuous_interaction_sec = float(continuous_interaction_sec)
        self.repeated_interaction_window_sec = float(repeated_interaction_window_sec)
        self.alert_cooldown_sec = float(alert_cooldown_sec)
        self.departure_reset_sec = float(departure_reset_sec)

        self.region_mapper = VehicleInteractionRegionMapper()
        self.start_detector = StartAttemptDetector()
        self.risk_engine = RiskAssessmentEngine(
            other_vehicle_proximity_sec=other_vehicle_proximity_sec,
            continuous_interaction_sec=continuous_interaction_sec,
            loitering_warning_sec=loitering_warning_sec,
            extended_interaction_sec=extended_interaction_sec,
        )
        self._pairs: dict[tuple[int, int], _InteractionPairMemory] = {}
        self._event_seq = 0

    def reset(self) -> None:
        self._pairs.clear()
        self.start_detector.reset()
        self._event_seq = 0

    def set_config(
        self,
        other_vehicle_proximity_sec: float | None = None,
        continuous_interaction_sec: float | None = None,
        repeated_interaction_window_sec: float | None = None,
        loitering_warning_sec: float | None = None,
        extended_interaction_sec: float | None = None,
        alert_cooldown_sec: float | None = None,
    ) -> None:
        if other_vehicle_proximity_sec is not None:
            self.other_vehicle_proximity_sec = float(other_vehicle_proximity_sec)
            self.risk_engine.other_vehicle_proximity_sec = float(other_vehicle_proximity_sec)
        if continuous_interaction_sec is not None:
            self.continuous_interaction_sec = float(continuous_interaction_sec)
            self.risk_engine.continuous_interaction_sec = float(continuous_interaction_sec)
        if repeated_interaction_window_sec is not None:
            self.repeated_interaction_window_sec = float(repeated_interaction_window_sec)
        if loitering_warning_sec is not None:
            self.risk_engine.loitering_warning_sec = float(loitering_warning_sec)
        if extended_interaction_sec is not None:
            self.risk_engine.extended_interaction_sec = float(extended_interaction_sec)
        if alert_cooldown_sec is not None:
            self.alert_cooldown_sec = float(alert_cooldown_sec)

    def _record_step(
        self,
        mem: _InteractionPairMemory,
        stage: str,
        description: str,
        timestamp_sec: float,
        severity: SeverityLevel,
        unique_stage: bool = True,
    ) -> None:
        if unique_stage and stage in mem.recorded_stages:
            return
        mem.recorded_stages.add(stage)
        wall_time = datetime.now(timezone.utc).strftime("%H:%M:%S")
        mem.timeline.append(
            {
                "step_time": wall_time,
                "video_timestamp_sec": round(timestamp_sec, 2),
                "stage": stage,
                "description": description,
                "severity": severity.value,
            }
        )
        if len(mem.timeline) > 30:
            mem.timeline.pop(0)

    def evaluate(
        self,
        proximities: list[SpatialProximityResult],
        tracks_by_id: dict[int, TrackedObject],
        vehicle_sessions: dict[int, VehicleSessionState],
        associations: dict[int, PersonVehicleAssociation],
        pose_analyzer: YOLO11PoseAnalyzer,
        pose_snapshots: dict[int, PersonPoseSnapshot],
        timestamp_sec: float,
    ) -> list[CrossVehicleInteractionResult]:
        results: list[CrossVehicleInteractionResult] = []
        seen_keys: set[tuple[int, int]] = set()

        for prox in proximities:
            p = tracks_by_id.get(prox.person_id)
            v = tracks_by_id.get(prox.vehicle_id)
            if p is None or v is None:
                continue

            v_sess = vehicle_sessions.get(v.track_id)
            assoc = associations.get(p.track_id)
            prev_vid = assoc.associated_vehicle_id if assoc else None
            prev_vcls = assoc.vehicle_class if assoc else None
            is_cross_vehicle = prev_vid is not None and prev_vid != v.track_id

            # Consider parked vehicles (or departing after having parked)
            v_is_monitored_target = v.is_parked or bool(
                v_sess and (v_sess.state in (VehicleLifecycleState.PARKED, VehicleLifecycleState.OCCUPIED, VehicleLifecycleState.INTERACTION, VehicleLifecycleState.DEPARTING) and v_sess.parked_at_ts is not None)
            )
            if not v_is_monitored_target:
                continue

            key = (p.track_id, v.track_id)
            seen_keys.add(key)
            mem = self._pairs.get(key)
            if mem is None:
                self._event_seq += 1
                mem = _InteractionPairMemory(
                    event_uid=f"cvi_{int(timestamp_sec * 10)}_{self._event_seq:04d}",
                    person_id=p.track_id,
                    target_vehicle_id=v.track_id,
                )
                self._pairs[key] = mem

                # Backfill contextual arrival & separation steps from observed association ONLY
                if is_cross_vehicle and assoc:
                    if assoc.arrival_timestamp is not None:
                        self._record_step(
                            mem,
                            "ASSOCIATED_ARRIVAL",
                            f"P{p.track_id:03d} arrived with V{prev_vid:03d} ({prev_vcls})",
                            assoc.arrival_timestamp,
                            SeverityLevel.GREEN,
                        )
                    if assoc.parking_timestamp is not None:
                        self._record_step(
                            mem,
                            "ASSOCIATED_VEHICLE_PARKED",
                            f"V{prev_vid:03d} confirmed parked",
                            assoc.parking_timestamp,
                            SeverityLevel.GREEN,
                        )
                    if assoc.is_separated:
                        self._record_step(
                            mem,
                            "PERSON_SEPARATED",
                            f"P{p.track_id:03d} separated from V{prev_vid:03d}",
                            assoc.separated_since_ts or timestamp_sec,
                            SeverityLevel.GREEN,
                        )

            # Prune repeated interactions outside window
            cutoff = timestamp_sec - self.repeated_interaction_window_sec
            mem.approach_timestamps = [t for t in mem.approach_timestamps if t >= cutoff]

            if prox.is_proximate:
                if not mem.currently_proximate:
                    mem.currently_proximate = True
                    mem.prox_start_ts = timestamp_sec
                    mem.approach_timestamps.append(timestamp_sec)
                mem.last_prox_ts = timestamp_sec
                dur_sec = max(0.0, timestamp_sec - (mem.prox_start_ts or timestamp_sec))
            else:
                if mem.currently_proximate and mem.last_prox_ts is not None:
                    gap = timestamp_sec - mem.last_prox_ts
                    if gap >= self.departure_reset_sec:
                        mem.currently_proximate = False
                        mem.prox_start_ts = None
                        mem.phys_start_ts = None
                        dur_sec = 0.0
                    else:
                        dur_sec = max(0.0, mem.last_prox_ts - (mem.prox_start_ts or mem.last_prox_ts))
                else:
                    dur_sec = 0.0

            pose_cues: TemporalPoseCues = pose_analyzer.analyze_temporal_cues(p, v)
            snap = pose_snapshots.get(p.track_id)
            probes = snap.get_probe_points(p.bbox) if snap else [("person_center", ((p.bbox[0] + p.bbox[2]) * 0.5, (p.bbox[1] + p.bbox[3]) * 0.5))]
            heading = v_sess.heading_vx if v_sess else 0.0
            region_matches: list[RegionContactMatch] = self.region_mapper.match_probes_to_regions(
                vehicle_bbox=v.bbox,
                vehicle_class=v.class_name,
                probes=probes,
                heading_vx=heading,
                vehicle_id=v.track_id,
            )

            # Measure continuous physical contact/interaction inside vehicle region or active pose cues
            has_phys_contact = prox.is_proximate and (
                len(region_matches) > 0
                or pose_cues.reaching_toward_vehicle
                or pose_cues.repeated_hand_movement
                or pose_cues.mounting_or_sitting
            )
            if has_phys_contact:
                if mem.phys_start_ts is None:
                    mem.phys_start_ts = timestamp_sec
                phys_dur = max(0.0, timestamp_sec - mem.phys_start_ts)
            else:
                phys_dur = 0.0

            eff_dur = max(dur_sec, phys_dur)
            start_attempt: StartAttemptAssessment = self.start_detector.evaluate(
                person=p,
                vehicle=v,
                vehicle_session=v_sess,
                pose_cues=pose_cues,
                region_matches=region_matches,
                interaction_duration_sec=eff_dur,
                is_cross_vehicle=is_cross_vehicle,
                timestamp_sec=timestamp_sec,
            )

            risk: RiskAssessmentResult = self.risk_engine.evaluate(
                person=p,
                target_vehicle=v,
                proximity=prox,
                association=assoc,
                pose_cues=pose_cues,
                region_matches=region_matches,
                start_attempt=start_attempt,
                interaction_duration_sec=eff_dur,
                repeated_count=len(mem.approach_timestamps),
                physical_interaction_sec=phys_dur,
            )

            # Determine exact 10-state CrossVehicleState transition
            if dur_sec == 0.0 and not start_attempt.vehicle_moved_after_interaction:
                if mem.was_elevated:
                    state = CrossVehicleState.RESOLVED
                    self._record_step(
                        mem,
                        "RESOLVED",
                        f"P{p.track_id:03d} ended proximity/interaction with V{v.track_id:03d}",
                        timestamp_sec,
                        SeverityLevel.GREEN,
                        unique_stage=False,
                    )
                    mem.was_elevated = False
                elif assoc and assoc.is_separated:
                    state = CrossVehicleState.PERSON_SEPARATED
                elif assoc and assoc.parking_timestamp is not None:
                    state = CrossVehicleState.ASSOCIATED_VEHICLE_PARKED
                else:
                    state = CrossVehicleState.NORMAL
            elif start_attempt.vehicle_moved_after_interaction and risk.severity in (SeverityLevel.RED, SeverityLevel.ORANGE):
                state = CrossVehicleState.HIGH_PRIORITY_REVIEW if risk.severity == SeverityLevel.RED else CrossVehicleState.VEHICLE_MOVEMENT_DETECTED
                mem.was_elevated = True
            elif risk.severity == SeverityLevel.RED:
                state = CrossVehicleState.HIGH_PRIORITY_REVIEW
                mem.was_elevated = True
            elif start_attempt.is_possible_start_attempt:
                state = CrossVehicleState.POSSIBLE_START_ATTEMPT
                mem.was_elevated = True
            elif phys_dur >= min(self.continuous_interaction_sec, 1.5) or (has_phys_contact and dur_sec >= 1.5):
                state = CrossVehicleState.PHYSICAL_INTERACTION
                mem.was_elevated = True
            elif dur_sec >= self.other_vehicle_proximity_sec:
                state = CrossVehicleState.OTHER_VEHICLE_PROXIMITY
                mem.was_elevated = True
            else:
                state = CrossVehicleState.APPROACHING_OTHER_VEHICLE if is_cross_vehicle else CrossVehicleState.NORMAL

            # Append observed timeline milestones dynamically
            if state == CrossVehicleState.APPROACHING_OTHER_VEHICLE:
                self._record_step(mem, "APPROACHING_OTHER_VEHICLE", f"P{p.track_id:03d} approached parked V{v.track_id:03d}", timestamp_sec, risk.severity)
            elif state == CrossVehicleState.OTHER_VEHICLE_PROXIMITY:
                self._record_step(mem, "OTHER_VEHICLE_PROXIMITY", f"P{p.track_id:03d} remained near parked V{v.track_id:03d} ({dur_sec:.1f}s)", timestamp_sec, risk.severity)
            elif state == CrossVehicleState.PHYSICAL_INTERACTION:
                reg_label = region_matches[0].region_name if region_matches else "vehicle exterior"
                self._record_step(mem, "PHYSICAL_INTERACTION", f"Physical interaction observed near {reg_label} of V{v.track_id:03d}", timestamp_sec, risk.severity)
            elif state == CrossVehicleState.POSSIBLE_START_ATTEMPT:
                self._record_step(mem, "POSSIBLE_START_ATTEMPT", f"{start_attempt.label} on V{v.track_id:03d}", timestamp_sec, risk.severity)
            elif state in (CrossVehicleState.VEHICLE_MOVEMENT_DETECTED, CrossVehicleState.HIGH_PRIORITY_REVIEW):
                self._record_step(mem, state.value, f"{start_attempt.label}: {risk.explanation}", timestamp_sec, risk.severity)

            mem.state = state
            alert_triggered = False
            if risk.alert_worthy and (timestamp_sec - mem.last_alert_ts) >= self.alert_cooldown_sec:
                mem.last_alert_ts = timestamp_sec
                alert_triggered = True

            results.append(
                CrossVehicleInteractionResult(
                    event_uid=mem.event_uid,
                    person_id=p.track_id,
                    previous_vehicle_id=prev_vid,
                    previous_vehicle_class=prev_vcls,
                    target_vehicle_id=v.track_id,
                    target_vehicle_class=v.class_name,
                    state=state,
                    severity=risk.severity,
                    interaction_duration_sec=eff_dur,
                    repeated_count=len(mem.approach_timestamps),
                    heuristic_risk_score=risk.heuristic_risk_score,
                    evidence_reliability=risk.evidence_reliability,
                    start_attempt_label=start_attempt.label,
                    explanation=risk.explanation,
                    regions_contacted=[r.to_dict() for r in region_matches[:3]],
                    pose_cues=pose_cues.to_dict(),
                    timeline=list(mem.timeline),
                    alert_triggered=alert_triggered,
                    is_cross_vehicle=is_cross_vehicle,
                )
            )

        # Garbage-collect vanished pairs after window expiry
        for k in list(self._pairs.keys()):
            if k not in seen_keys:
                m = self._pairs[k]
                if m.last_prox_ts is not None and (timestamp_sec - m.last_prox_ts) > 60.0:
                    self._pairs.pop(k, None)

        return results
