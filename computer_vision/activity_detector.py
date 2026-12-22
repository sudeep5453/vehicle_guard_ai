"""Temporal suspicious activity state machine using real elapsed video timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field

from computer_vision.types import (
    ActivityState,
    ActivityStatus,
    SpatialProximityResult,
    TrackedObject,
)


@dataclass
class _PairMemory:
    person_id: int
    vehicle_id: int
    state: ActivityState = ActivityState.NORMAL
    episode_start_ts: float | None = None
    last_proximate_ts: float | None = None
    last_alert_ts: float = -1e9
    approach_timestamps: list[float] = field(default_factory=list)
    currently_in_episode: bool = False
    was_elevated: bool = False
    was_parked: bool = False
    had_interaction: bool = False


class ActivityDetector:
    """Monitors tracked person-vehicle pairs across time to detect proximity, loitering,
    repeated approaches, and extended interactions requiring human review.

    Ethical & Analytical Guardrail:
    - Uses real elapsed video timestamps rather than fixed frame counts.
    - Does NOT infer vehicle ownership, authorization, identity, or criminal intent.
    - Red alerts denote review-worthy behavioral events, not proof of criminal activity.
    """

    def __init__(
        self,
        proximity_warning_sec: float = 3.0,
        loitering_warning_sec: float = 10.0,
        extended_interaction_sec: float = 20.0,
        alert_cooldown_sec: float = 30.0,
        repeated_approach_window_sec: float = 45.0,
        repeated_approach_count: int = 3,
        departure_reset_sec: float = 2.0,
        require_parked_vehicle: bool = True,
    ) -> None:
        self.proximity_warning_sec = float(proximity_warning_sec)
        self.loitering_warning_sec = float(loitering_warning_sec)
        self.extended_interaction_sec = float(extended_interaction_sec)
        self.alert_cooldown_sec = float(alert_cooldown_sec)
        self.repeated_approach_window_sec = float(repeated_approach_window_sec)
        self.repeated_approach_count = max(2, int(repeated_approach_count))
        self.departure_reset_sec = float(departure_reset_sec)
        self.require_parked_vehicle = bool(require_parked_vehicle)

        self._pairs: dict[tuple[int, int], _PairMemory] = {}

    def reset(self) -> None:
        self._pairs.clear()

    def update_thresholds(
        self,
        proximity_warning_sec: float | None = None,
        loitering_warning_sec: float | None = None,
        extended_interaction_sec: float | None = None,
        alert_cooldown_sec: float | None = None,
    ) -> None:
        if proximity_warning_sec is not None:
            self.proximity_warning_sec = max(0.5, float(proximity_warning_sec))
        if loitering_warning_sec is not None:
            self.loitering_warning_sec = max(self.proximity_warning_sec + 0.5, float(loitering_warning_sec))
        if extended_interaction_sec is not None:
            self.extended_interaction_sec = max(
                self.loitering_warning_sec + 0.5, float(extended_interaction_sec)
            )
        if alert_cooldown_sec is not None:
            self.alert_cooldown_sec = max(1.0, float(alert_cooldown_sec))

    def update(
        self,
        proximities: list[SpatialProximityResult],
        tracks_by_id: dict[int, TrackedObject],
        timestamp_sec: float,
    ) -> list[ActivityStatus]:
        statuses: list[ActivityStatus] = []
        seen_keys: set[tuple[int, int]] = set()

        for prox in proximities:
            key = (prox.person_id, prox.vehicle_id)
            seen_keys.add(key)
            person = tracks_by_id.get(prox.person_id)
            vehicle = tracks_by_id.get(prox.vehicle_id)
            if person is None or vehicle is None:
                continue

            # Evaluate suspicious duration primarily against parked vehicles
            eligible_vehicle = vehicle.is_parked or (not self.require_parked_vehicle)
            mem = self._pairs.get(key)
            if mem is None:
                mem = _PairMemory(
                    person_id=prox.person_id,
                    vehicle_id=prox.vehicle_id,
                    was_parked=vehicle.is_parked,
                )
                self._pairs[key] = mem

            vehicle_moved_after_interaction = (
                mem.was_parked and not vehicle.is_parked and mem.had_interaction
            )
            mem.was_parked = vehicle.is_parked

            # Prune expired approach episodes outside rolling window
            cutoff = timestamp_sec - self.repeated_approach_window_sec
            mem.approach_timestamps = [t for t in mem.approach_timestamps if t >= cutoff]

            if prox.is_proximate and eligible_vehicle:
                if not mem.currently_in_episode:
                    mem.currently_in_episode = True
                    mem.episode_start_ts = timestamp_sec
                    mem.approach_timestamps.append(timestamp_sec)
                mem.last_proximate_ts = timestamp_sec
                start_ts = mem.episode_start_ts if mem.episode_start_ts is not None else timestamp_sec
                duration_sec = max(0.0, timestamp_sec - start_ts)
            else:
                if mem.currently_in_episode and mem.last_proximate_ts is not None:
                    gap = timestamp_sec - mem.last_proximate_ts
                    if gap >= self.departure_reset_sec or vehicle_moved_after_interaction:
                        mem.currently_in_episode = False
                        mem.episode_start_ts = None
                        duration_sec = 0.0
                    else:
                        # Hysteresis bridge during brief occlusion or edge jitter
                        start_ts = (
                            mem.episode_start_ts
                            if mem.episode_start_ts is not None
                            else mem.last_proximate_ts
                        )
                        duration_sec = max(0.0, mem.last_proximate_ts - start_ts)
                else:
                    duration_sec = 0.0

            approach_count = len(mem.approach_timestamps)
            repeated_flag = approach_count >= self.repeated_approach_count

            # State machine transitions
            alert_triggered = False
            if vehicle_moved_after_interaction and mem.was_elevated:
                state = ActivityState.RESOLVED
                activity_type = "Vehicle departed after person interaction (review resolved)"
                mem.was_elevated = False
                mem.had_interaction = False
            elif duration_sec == 0.0 and not repeated_flag:
                if mem.was_elevated:
                    state = ActivityState.RESOLVED
                    activity_type = "Person departed proximity zone (event resolved)"
                    mem.was_elevated = False
                    mem.had_interaction = False
                else:
                    state = ActivityState.NORMAL
                    activity_type = "Normal activity"
            elif duration_sec >= self.extended_interaction_sec or repeated_flag:
                state = ActivityState.INTERACTION_REVIEW
                mem.was_elevated = True
                mem.had_interaction = True
                if repeated_flag and duration_sec < self.extended_interaction_sec:
                    activity_type = "Repeated approach pattern (review recommended)"
                else:
                    activity_type = "Extended interaction requiring review"

                if (timestamp_sec - mem.last_alert_ts) >= self.alert_cooldown_sec:
                    state = ActivityState.ALERT
                    mem.last_alert_ts = timestamp_sec
                    alert_triggered = True
            elif duration_sec >= self.loitering_warning_sec:
                state = ActivityState.LOITERING
                mem.was_elevated = True
                mem.had_interaction = True
                activity_type = "Prolonged loitering near parked vehicle"
                if (timestamp_sec - mem.last_alert_ts) >= self.alert_cooldown_sec:
                    # Also surface warning alert on loitering escalation when cooldown permits
                    state = ActivityState.ALERT
                    mem.last_alert_ts = timestamp_sec
                    alert_triggered = True
            elif duration_sec >= self.proximity_warning_sec:
                state = ActivityState.PROXIMITY
                mem.was_elevated = True
                activity_type = "Person near parked vehicle"
            else:
                state = ActivityState.NORMAL
                activity_type = (
                    "Passing near parked vehicle" if prox.is_proximate else "Normal activity"
                )

            mem.state = state
            conf = min(person.confidence, vehicle.confidence)

            statuses.append(
                ActivityStatus(
                    pair_key=key,
                    person_id=prox.person_id,
                    vehicle_id=prox.vehicle_id,
                    state=state,
                    activity_type=activity_type,
                    duration_sec=duration_sec,
                    approach_count=approach_count,
                    confidence=conf,
                    method=prox.method,
                    is_parked_vehicle=vehicle.is_parked,
                    alert_triggered=alert_triggered,
                    details={
                        "distance_px": round(prox.distance_px, 2),
                        "threshold_px": round(prox.threshold_px, 2),
                        "normalized_distance": round(prox.normalized_distance, 3),
                        "depth_difference": (
                            round(prox.depth_difference, 4)
                            if prox.depth_difference is not None
                            else None
                        ),
                        "rejected_by_depth": prox.rejected_by_depth,
                        "rejected_by_perspective": prox.rejected_by_perspective,
                        "reason": prox.reason,
                    },
                )
            )

        # Garbage collect pair memories whose tracks vanished long ago
        for key in list(self._pairs.keys()):
            if key not in seen_keys:
                mem = self._pairs[key]
                if mem.last_proximate_ts is not None and (
                    timestamp_sec - mem.last_proximate_ts
                ) > max(self.departure_reset_sec * 3.0, self.repeated_approach_window_sec):
                    self._pairs.pop(key, None)

        return statuses
