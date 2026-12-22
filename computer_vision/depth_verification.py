"""Method C: 3D Relative Depth-Based Verification combining adaptive 2D proximity with DPT depth."""

from __future__ import annotations

import numpy as np

from computer_vision.adaptive_perspective import AdaptivePerspectiveAnalyzer
from computer_vision.depth_estimation import MonocularDepthEstimator
from computer_vision.types import SpatialMethod, SpatialProximityResult, TrackedObject


class DepthVerificationAnalyzer:
    """Combines perspective-normalized 2D footprint checks with monocular relative depth consistency."""

    def __init__(
        self,
        adaptive_analyzer: AdaptivePerspectiveAnalyzer,
        depth_estimator: MonocularDepthEstimator,
        depth_diff_threshold: float = 0.18,
    ) -> None:
        self.adaptive_analyzer = adaptive_analyzer
        self.depth_estimator = depth_estimator
        self.depth_diff_threshold = float(depth_diff_threshold)

    def evaluate_pair(
        self,
        person: TrackedObject,
        vehicle: TrackedObject,
        depth_map: np.ndarray | None,
        frame_height: int = 720,
    ) -> SpatialProximityResult:
        base = self.adaptive_analyzer.evaluate_pair(person, vehicle, frame_height=frame_height)

        if depth_map is None:
            return SpatialProximityResult(
                person_id=person.track_id,
                vehicle_id=vehicle.track_id,
                method=SpatialMethod.DEPTH_VERIFICATION.value,
                is_proximate=base.is_proximate,
                distance_px=base.distance_px,
                threshold_px=base.threshold_px,
                normalized_distance=base.normalized_distance,
                perspective_scale=base.perspective_scale,
                rejected_by_perspective=base.rejected_by_perspective,
                reason=f"Depth map unavailable; fallback to adaptive ({base.reason})",
            )

        p_depth, _ = self.depth_estimator.sample_object_depth(
            depth_map, person.bbox, is_person=True
        )
        v_depth, _ = self.depth_estimator.sample_object_depth(
            depth_map, vehicle.bbox, is_person=False
        )
        person.relative_depth = p_depth
        vehicle.relative_depth = v_depth

        if p_depth is None or v_depth is None:
            return SpatialProximityResult(
                person_id=person.track_id,
                vehicle_id=vehicle.track_id,
                method=SpatialMethod.DEPTH_VERIFICATION.value,
                is_proximate=base.is_proximate,
                distance_px=base.distance_px,
                threshold_px=base.threshold_px,
                normalized_distance=base.normalized_distance,
                perspective_scale=base.perspective_scale,
                person_relative_depth=p_depth,
                vehicle_relative_depth=v_depth,
                rejected_by_perspective=base.rejected_by_perspective,
                reason="ROI depth sample empty; fallback to adaptive result",
            )

        depth_diff = abs(p_depth - v_depth)
        depth_consistent = depth_diff <= self.depth_diff_threshold

        # Reject 2D proximity if relative depth places person and vehicle in separate depth planes
        rejected_by_depth = base.is_proximate and not depth_consistent
        is_proximate = base.is_proximate and depth_consistent

        if rejected_by_depth:
            reason = (
                f"Rejected by 3D depth check: |d_p={p_depth:.3f} - d_v={v_depth:.3f}| = "
                f"{depth_diff:.3f} > {self.depth_diff_threshold:.3f}"
            )
        elif is_proximate:
            reason = (
                f"3D depth verified (diff={depth_diff:.3f} <= {self.depth_diff_threshold:.3f}, "
                f"2D={base.distance_px:.1f}px)"
            )
        else:
            reason = base.reason

        return SpatialProximityResult(
            person_id=person.track_id,
            vehicle_id=vehicle.track_id,
            method=SpatialMethod.DEPTH_VERIFICATION.value,
            is_proximate=is_proximate,
            distance_px=base.distance_px,
            threshold_px=base.threshold_px,
            normalized_distance=base.normalized_distance,
            perspective_scale=base.perspective_scale,
            person_relative_depth=p_depth,
            vehicle_relative_depth=v_depth,
            depth_difference=depth_diff,
            rejected_by_perspective=base.rejected_by_perspective,
            rejected_by_depth=rejected_by_depth,
            reason=reason,
        )

    def evaluate_frame(
        self,
        persons: list[TrackedObject],
        vehicles: list[TrackedObject],
        depth_map: np.ndarray | None,
        frame_height: int = 720,
    ) -> list[SpatialProximityResult]:
        return [
            self.evaluate_pair(person, vehicle, depth_map=depth_map, frame_height=frame_height)
            for person in persons
            for vehicle in vehicles
        ]
