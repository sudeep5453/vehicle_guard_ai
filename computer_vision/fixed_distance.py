"""Method A: Baseline Fixed 2D Euclidean Thresholding for person-vehicle proximity."""

from __future__ import annotations

from computer_vision.geometry import euclidean_distance, ground_contact_point
from computer_vision.types import SpatialMethod, SpatialProximityResult, TrackedObject


class FixedDistanceAnalyzer:
    """Baseline spatial strategy using a fixed pixel threshold between ground-contact points."""

    def __init__(self, distance_threshold_px: float = 120.0) -> None:
        self.distance_threshold_px = float(distance_threshold_px)

    def evaluate_pair(
        self,
        person: TrackedObject,
        vehicle: TrackedObject,
    ) -> SpatialProximityResult:
        p_ground = ground_contact_point(person.bbox)
        v_ground = ground_contact_point(vehicle.bbox)
        dist_px = euclidean_distance(p_ground, v_ground)
        thresh = max(1.0, self.distance_threshold_px)
        is_proximate = dist_px <= thresh
        norm_dist = dist_px / thresh

        return SpatialProximityResult(
            person_id=person.track_id,
            vehicle_id=vehicle.track_id,
            method=SpatialMethod.FIXED_2D.value,
            is_proximate=is_proximate,
            distance_px=dist_px,
            threshold_px=thresh,
            normalized_distance=norm_dist,
            perspective_scale=1.0,
            reason=(
                f"Fixed 2D ground-contact distance {dist_px:.1f}px <= {thresh:.1f}px"
                if is_proximate
                else f"Fixed 2D distance {dist_px:.1f}px > {thresh:.1f}px"
            ),
        )

    def evaluate_frame(
        self,
        persons: list[TrackedObject],
        vehicles: list[TrackedObject],
    ) -> list[SpatialProximityResult]:
        results: list[SpatialProximityResult] = []
        for person in persons:
            for vehicle in vehicles:
                results.append(self.evaluate_pair(person, vehicle))
        return results
