"""Method B: Adaptive Perspective Thresholding using bbox scale, image position, and optional homography."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from computer_vision.geometry import (
    bbox_dimensions,
    build_ground_homography,
    euclidean_distance,
    ground_contact_point,
    point_to_box_footprint_distance,
    project_point_homography,
)
from computer_vision.types import SpatialMethod, SpatialProximityResult, TrackedObject


class AdaptivePerspectiveAnalyzer:
    """Scale-normalized perspective proximity estimator with optional homography calibration.

    Key insights for reducing perspective-induced false alarms:
    1. Perspective scale grows with proximity to the camera (larger bounding box height and
       lower y-position in a downward-tilted CCTV view).
    2. Distant pedestrians who project near the top of a foreground vehicle have a large
       vertical ground-plane offset (|p_y2 - v_y2|) relative to their apparent scale, and
       a large mismatch in local apparent scale.
    3. Measuring from the person's foot point to the vehicle's ground footprint strip avoids
       missed detections on wide foreground vehicles.
    """

    def __init__(
        self,
        adaptive_distance_ratio: float = 0.95,
        base_reference_px: float = 110.0,
        min_scale: float = 0.35,
        max_scale: float = 2.50,
        max_ground_y_mismatch_ratio: float = 0.85,
        homography_distance_thresh: float | None = None,
    ) -> None:
        self.adaptive_distance_ratio = float(adaptive_distance_ratio)
        self.base_reference_px = float(base_reference_px)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.max_ground_y_mismatch_ratio = float(max_ground_y_mismatch_ratio)
        self.homography_matrix: np.ndarray | None = None
        self.homography_distance_thresh = homography_distance_thresh

    def calibrate_homography(
        self,
        image_points: Iterable[tuple[float, float]],
        world_points: Iterable[tuple[float, float]],
        world_threshold: float = 1.8,
    ) -> bool:
        matrix = build_ground_homography(image_points, world_points)
        if matrix is None:
            return False
        self.homography_matrix = matrix
        self.homography_distance_thresh = float(world_threshold)
        return True

    def clear_homography(self) -> None:
        self.homography_matrix = None
        self.homography_distance_thresh = None

    def estimate_local_scale(
        self,
        person: TrackedObject,
        vehicle: TrackedObject,
        frame_height: int,
    ) -> tuple[float, float]:
        """Return (characteristic_scale_px, relative_perspective_scale)."""
        _, p_h = bbox_dimensions(person.bbox)
        v_w, v_h = bbox_dimensions(vehicle.bbox)
        _, p_y2 = ground_contact_point(person.bbox)
        _, v_y2 = ground_contact_point(vehicle.bbox)

        # Typical human standing height ~1.7m, car height ~1.5m -> blend person height & vehicle minor dim
        vehicle_char = max(24.0, min(v_w, v_h * 1.2))
        object_scale = 0.65 * p_h + 0.35 * vehicle_char

        # Vertical ground-plane position factor (0.55 near horizon -> 1.35 near bottom edge)
        fh = max(1.0, float(frame_height))
        avg_y_norm = min(1.0, max(0.0, 0.5 * (p_y2 + v_y2) / fh))
        position_factor = 0.65 + 0.70 * avg_y_norm

        local_scale_px = max(24.0, object_scale * (0.75 + 0.25 * position_factor))
        rel_scale = min(
            self.max_scale,
            max(self.min_scale, local_scale_px / max(self.base_reference_px, 1.0)),
        )
        return local_scale_px, rel_scale

    def evaluate_pair(
        self,
        person: TrackedObject,
        vehicle: TrackedObject,
        frame_height: int = 720,
    ) -> SpatialProximityResult:
        p_ground = ground_contact_point(person.bbox)
        v_ground = ground_contact_point(vehicle.bbox)

        if self.homography_matrix is not None and self.homography_distance_thresh is not None:
            p_world = project_point_homography(p_ground, self.homography_matrix)
            v_world = project_point_homography(v_ground, self.homography_matrix)
            world_dist = euclidean_distance(p_world, v_world)
            thresh = max(0.1, self.homography_distance_thresh)
            is_proximate = world_dist <= thresh
            return SpatialProximityResult(
                person_id=person.track_id,
                vehicle_id=vehicle.track_id,
                method=SpatialMethod.ADAPTIVE_PERSPECTIVE.value,
                is_proximate=is_proximate,
                distance_px=world_dist,
                threshold_px=thresh,
                normalized_distance=world_dist / thresh,
                perspective_scale=1.0,
                reason=(
                    f"Calibrated ground-plane distance {world_dist:.2f} <= {thresh:.2f}"
                    if is_proximate
                    else f"Calibrated ground-plane distance {world_dist:.2f} > {thresh:.2f}"
                ),
            )

        local_scale_px, rel_scale = self.estimate_local_scale(person, vehicle, frame_height)
        footprint_dist = point_to_box_footprint_distance(p_ground, vehicle.bbox)
        dynamic_thresh_px = self.adaptive_distance_ratio * local_scale_px

        # Check perspective plane alignment: distant background person vs foreground vehicle
        _, p_h = bbox_dimensions(person.bbox)
        _, v_h = bbox_dimensions(vehicle.bbox)
        ground_y_diff = abs(p_ground[1] - v_ground[1])
        scale_discrepancy = max(p_h, v_h) / max(1.0, min(p_h, v_h))

        rejected_by_perspective = False
        reason = ""

        # If foot planes are strongly separated vertically relative to person's scale AND
        # the person appears much smaller than the vehicle (classic far-pedestrian overlap), reject!
        if (
            ground_y_diff > self.max_ground_y_mismatch_ratio * max(p_h, 24.0)
            and p_ground[1] < v_ground[1] - 0.35 * v_h
            and scale_discrepancy > 1.75
        ):
            rejected_by_perspective = True
            is_proximate = False
            reason = (
                f"Rejected by perspective plane check (y_diff={ground_y_diff:.1f}px, "
                f"scale_ratio={scale_discrepancy:.2f})"
            )
        else:
            is_proximate = footprint_dist <= dynamic_thresh_px
            reason = (
                f"Adaptive footprint dist {footprint_dist:.1f}px <= dyn thresh {dynamic_thresh_px:.1f}px "
                f"(scale={rel_scale:.2f}x)"
                if is_proximate
                else f"Adaptive footprint dist {footprint_dist:.1f}px > {dynamic_thresh_px:.1f}px"
            )

        return SpatialProximityResult(
            person_id=person.track_id,
            vehicle_id=vehicle.track_id,
            method=SpatialMethod.ADAPTIVE_PERSPECTIVE.value,
            is_proximate=is_proximate,
            distance_px=footprint_dist,
            threshold_px=dynamic_thresh_px,
            normalized_distance=footprint_dist / max(dynamic_thresh_px, 1.0),
            perspective_scale=rel_scale,
            rejected_by_perspective=rejected_by_perspective,
            reason=reason,
        )

    def evaluate_frame(
        self,
        persons: list[TrackedObject],
        vehicles: list[TrackedObject],
        frame_height: int = 720,
    ) -> list[SpatialProximityResult]:
        return [
            self.evaluate_pair(person, vehicle, frame_height=frame_height)
            for person in persons
            for vehicle in vehicles
        ]
