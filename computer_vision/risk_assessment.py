"""Explainable configurable heuristic risk assessment & false-alarm reduction engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from computer_vision.interaction_regions import RegionContactMatch
from computer_vision.person_vehicle_association import PersonVehicleAssociation
from computer_vision.pose_analyzer import TemporalPoseCues
from computer_vision.start_attempt_detector import StartAttemptAssessment
from computer_vision.types import SeverityLevel, SpatialProximityResult, TrackedObject


@dataclass
class RiskAssessmentResult:
    heuristic_risk_score: float  # Strictly heuristic 0..100 score; NOT a probability of theft
    severity: SeverityLevel
    evidence_reliability: str  # HIGH | MEDIUM | LOW
    factors: list[str] = field(default_factory=list)
    suppression_reasons: list[str] = field(default_factory=list)
    explanation: str = ""
    alert_worthy: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "heuristic_risk_score": round(self.heuristic_risk_score, 1),
            "severity": self.severity.value,
            "evidence_reliability": self.evidence_reliability,
            "factors": list(self.factors),
            "suppression_reasons": list(self.suppression_reasons),
            "explanation": self.explanation,
            "alert_worthy": self.alert_worthy,
        }


class RiskAssessmentEngine:
    """Computes transparent multi-signal risk levels (GREEN / YELLOW / ORANGE / RED) with false-alarm gating."""

    def __init__(
        self,
        other_vehicle_proximity_sec: float = 3.0,
        continuous_interaction_sec: float = 5.0,
        loitering_warning_sec: float = 10.0,
        extended_interaction_sec: float = 20.0,
    ) -> None:
        self.other_vehicle_proximity_sec = float(other_vehicle_proximity_sec)
        self.continuous_interaction_sec = float(continuous_interaction_sec)
        self.loitering_warning_sec = float(loitering_warning_sec)
        self.extended_interaction_sec = float(extended_interaction_sec)

    def _is_walking_past(self, person: TrackedObject, vehicle: TrackedObject) -> bool:
        if len(person.history) < 4:
            return False
        recent = person.history[-8:]
        t0, x0, y0 = recent[0]
        t1, x1, y1 = recent[-1]
        dt = max(1e-3, t1 - t0)
        net_disp = math.hypot(x1 - x0, y1 - y0)
        path_len = sum(math.hypot(recent[i][1] - recent[i - 1][1], recent[i][2] - recent[i - 1][2]) for i in range(1, len(recent)))
        vw = max(20.0, person.bbox[3] - person.bbox[1])
        speed = net_disp / dt
        straightness = net_disp / max(1.0, path_len)
        return dt >= 0.6 and speed >= (0.35 * vw) and straightness >= 0.78

    def evaluate(
        self,
        person: TrackedObject,
        target_vehicle: TrackedObject,
        proximity: SpatialProximityResult,
        association: PersonVehicleAssociation | None,
        pose_cues: TemporalPoseCues | None,
        region_matches: list[RegionContactMatch],
        start_attempt: StartAttemptAssessment,
        interaction_duration_sec: float,
        repeated_count: int,
        physical_interaction_sec: float | None = None,
    ) -> RiskAssessmentResult:
        factors: list[str] = []
        suppressions: list[str] = []

        # If Adaptive Perspective or 3D Depth rejected proximity (camera overlap behind vehicle) -> suppress cleanly
        if not proximity.is_proximate:
            suppressions.append("no_valid_spatial_proximity")
            if proximity.rejected_by_perspective or proximity.rejected_by_depth:
                suppressions.append("perspective_or_depth_false_proximity_rejected")
            return RiskAssessmentResult(
                heuristic_risk_score=0.0,
                severity=SeverityLevel.GREEN,
                evidence_reliability="HIGH" if not person.recovered_from_occlusion else "MEDIUM",
                factors=factors,
                suppression_reasons=suppressions,
                explanation="Normal scene activity (spatial check negative or depth/perspective filtered).",
                alert_worthy=False,
            )

        is_own_assoc = bool(
            association
            and association.associated_vehicle_id is not None
            and association.associated_vehicle_id == target_vehicle.track_id
        )
        is_cross_vehicle = bool(
            association
            and association.associated_vehicle_id is not None
            and association.associated_vehicle_id != target_vehicle.track_id
        )

        score = 8.0

        # 1. Cross-vehicle vs own vehicle vs pedestrian walk-in context
        if is_cross_vehicle:
            if association and association.association_status == "PASSENGER_OR_SHARED":
                score += 12.0
                factors.append(
                    f"Prior passenger/shared arrival near V{association.associated_vehicle_id:03d}, now at V{target_vehicle.track_id:03d}"
                )
            else:
                score += 20.0
                factors.append(
                    f"Arrived with V{association.associated_vehicle_id:03d} ({association.vehicle_class}) and moved to parked V{target_vehicle.track_id:03d}"
                )
        elif is_own_assoc:
            suppressions.append("returning_to_previously_associated_vehicle")
            score -= 22.0
        else:
            factors.append("Unassociated pedestrian interacting near parked vehicle")

        # 2. Temporal proximity & physical interaction duration
        phys_dur = (
            interaction_duration_sec
            if physical_interaction_sec is None
            else max(0.0, float(physical_interaction_sec))
        )
        if interaction_duration_sec >= self.other_vehicle_proximity_sec:
            score += 14.0
            factors.append(f"Sustained presence near parked V{target_vehicle.track_id:03d} ({interaction_duration_sec:.1f}s)")
        if phys_dur >= self.continuous_interaction_sec:
            score += 14.0
            factors.append(f"Continuous physical interaction ({phys_dur:.1f}s)")
        if interaction_duration_sec >= self.loitering_warning_sec:
            score += 10.0
            factors.append("Extended loitering duration reached")
        if interaction_duration_sec >= self.extended_interaction_sec:
            score += 12.0

        if repeated_count >= 2:
            score += 12.0
            factors.append(f"Repeated interaction approaches ({repeated_count}x)")

        # 3. Pose cues & region evidence
        pose_reliable = bool(pose_cues and pose_cues.pose_reliable)
        if pose_cues and not pose_reliable:
            suppressions.append("pose_confidence_insufficient_or_occluded")

        if pose_reliable and pose_cues:
            if pose_cues.reaching_toward_vehicle:
                score += 8.0
                factors.append("Multi-frame reaching posture toward vehicle")
            if pose_cues.repeated_hand_movement:
                score += 14.0
                factors.append("Repeated wrist/hand movement near vehicle")
            if pose_cues.bending_toward_vehicle:
                score += 6.0
                factors.append("Sustained bending posture near vehicle")
            if pose_cues.mounting_or_sitting:
                score += 18.0
                factors.append("Person seated/mounted on parked vehicle")

        if region_matches:
            top_reg = region_matches[0]
            if any(k in top_reg.region_name for k in ("handlebar", "ignition", "door")):
                score += 10.0
                factors.append(f"Contact near {top_reg.region_name}")

        # 4. Start attempt / post-interaction vehicle movement
        if start_attempt.is_possible_start_attempt:
            score += 16.0
            factors.append(start_attempt.label)
        if start_attempt.vehicle_moved_after_interaction:
            score += 26.0
            factors.append("Target parked vehicle moved during/after interaction")

        # 5. False-alarm suppression signals
        walking_past = self._is_walking_past(person, target_vehicle) and interaction_duration_sec < self.other_vehicle_proximity_sec
        if walking_past and not start_attempt.mounting_detected:
            score = min(score, 22.0)
            suppressions.append("walking_past_trajectory_suppressed")

        if interaction_duration_sec < 1.5 and not start_attempt.vehicle_moved_after_interaction and not start_attempt.mounting_detected:
            score = min(score, 24.0)
            suppressions.append("brief_incidental_proximity")

        id_uncertain = person.recovered_from_occlusion or (association is not None and association.uncertain_tracking)
        if id_uncertain:
            score -= 18.0
            suppressions.append("tracker_id_uncertainty_after_occlusion")

        score = max(0.0, min(100.0, score))

        # Severity gating: RED requires strong multi-signal corroboration and reliable tracking
        if score >= 70.0 and not walking_past and not id_uncertain:
            severity = SeverityLevel.RED
            alert_worthy = True
        elif score >= 48.0 and not walking_past:
            severity = SeverityLevel.ORANGE
            alert_worthy = True
        elif score >= 26.0:
            severity = SeverityLevel.YELLOW
            alert_worthy = False
        else:
            severity = SeverityLevel.GREEN
            alert_worthy = False

        # Own-vehicle return never triggers RED without clear movement/tampering conflict
        if is_own_assoc and not start_attempt.vehicle_moved_after_interaction:
            if severity == SeverityLevel.RED:
                severity = SeverityLevel.YELLOW
            alert_worthy = False

        if pose_reliable and not id_uncertain:
            reliability = "HIGH"
        elif id_uncertain or (pose_cues and not pose_reliable):
            reliability = "LOW"
        else:
            reliability = "MEDIUM"

        if factors:
            explanation = "; ".join(factors)
            if suppressions:
                explanation += f" [Mitigated by: {', '.join(suppressions)}]"
        else:
            explanation = "Brief or incidental proximity near vehicle."

        return RiskAssessmentResult(
            heuristic_risk_score=score,
            severity=severity,
            evidence_reliability=reliability,
            factors=factors,
            suppression_reasons=suppressions,
            explanation=explanation,
            alert_worthy=alert_worthy,
        )
