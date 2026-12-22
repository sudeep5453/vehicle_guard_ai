"""Configurable and approximate vehicle interaction regions for motorcycles and cars."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from computer_vision.geometry import BBox, bbox_dimensions


@dataclass(slots=True)
class InteractionRegionBox:
    name: str
    bbox: BBox
    vehicle_class: str
    is_approximate: bool = True
    source_type: str = "bbox_subdivision"  # bbox_subdivision | calibrated_polygon | segmentation

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bbox": [round(float(v), 1) for v in self.bbox],
            "vehicle_class": self.vehicle_class,
            "is_approximate": self.is_approximate,
            "source_type": self.source_type,
        }


@dataclass(slots=True)
class RegionContactMatch:
    region_name: str
    distance_px: float
    normalized_distance: float
    inside_region: bool
    is_approximate: bool
    probe_point: tuple[float, float]
    probe_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_name": self.region_name,
            "distance_px": round(self.distance_px, 2),
            "normalized_distance": round(self.normalized_distance, 3),
            "inside_region": self.inside_region,
            "is_approximate": self.is_approximate,
            "probe_name": self.probe_name,
        }


def _point_to_box_distance(pt: tuple[float, float], box: BBox) -> tuple[float, bool]:
    px, py = pt
    x1, y1, x2, y2 = box
    cx = min(max(px, x1), x2)
    cy = min(max(py, y1), y2)
    inside = (x1 <= px <= x2) and (y1 <= py <= y2)
    return math.hypot(px - cx, py - cy), inside


class VehicleInteractionRegionMapper:
    """Computes vehicle interaction regions without claiming unverified OEM part segmentation.

    By default, subdivides bounding boxes into approximate functional zones and always marks them
    `is_approximate=True`. Calibrated camera-specific regions can override defaults cleanly.
    """

    def __init__(self, calibrated_regions: dict[str, dict[str, BBox]] | None = None) -> None:
        self.calibrated_regions: dict[str, dict[str, BBox]] = calibrated_regions or {}

    def set_calibrated_regions(self, regions: dict[str, dict[str, BBox]]) -> None:
        self.calibrated_regions = regions or {}

    def get_regions(
        self,
        vehicle_bbox: BBox,
        vehicle_class: str,
        heading_vx: float = 0.0,
        vehicle_id: int | None = None,
    ) -> list[InteractionRegionBox]:
        v_key = f"V{vehicle_id}" if vehicle_id is not None else ""
        if v_key and v_key in self.calibrated_regions:
            return [
                InteractionRegionBox(
                    name=r_name,
                    bbox=r_box,
                    vehicle_class=vehicle_class,
                    is_approximate=False,
                    source_type="calibrated_polygon",
                )
                for r_name, r_box in self.calibrated_regions[v_key].items()
            ]

        x1, y1, x2, y2 = vehicle_bbox
        w, h = bbox_dimensions(vehicle_bbox)
        cls_l = (vehicle_class or "car").lower()

        if cls_l in ("motorcycle", "bicycle"):
            # Orient handlebar/front toward recorded heading when known; keep balanced center span otherwise
            facing_right = heading_vx > 3.0
            facing_left = heading_vx < -3.0
            if facing_right:
                hb = (x1 + 0.55 * w, y1, x2, y1 + 0.42 * h)
                ig = (x1 + 0.48 * w, y1 + 0.14 * h, x1 + 0.85 * w, y1 + 0.45 * h)
                seat = (x1 + 0.18 * w, y1 + 0.25 * h, x1 + 0.58 * w, y1 + 0.60 * h)
                rear = (x1, y1 + 0.22 * h, x1 + 0.24 * w, y1 + 0.65 * h)
            elif facing_left:
                hb = (x1, y1, x1 + 0.45 * w, y1 + 0.42 * h)
                ig = (x1 + 0.15 * w, y1 + 0.14 * h, x1 + 0.52 * w, y1 + 0.45 * h)
                seat = (x1 + 0.42 * w, y1 + 0.25 * h, x1 + 0.82 * w, y1 + 0.60 * h)
                rear = (x1 + 0.76 * w, y1 + 0.22 * h, x2, y1 + 0.65 * h)
            else:
                hb = (x1 + 0.15 * w, y1, x1 + 0.85 * w, y1 + 0.42 * h)
                ig = (x1 + 0.28 * w, y1 + 0.14 * h, x1 + 0.72 * w, y1 + 0.46 * h)
                seat = (x1 + 0.20 * w, y1 + 0.26 * h, x1 + 0.80 * w, y1 + 0.62 * h)
                rear = (x1 + 0.68 * w, y1 + 0.22 * h, x2, y1 + 0.66 * h)

            return [
                InteractionRegionBox("handlebar (approx)", hb, cls_l, True),
                InteractionRegionBox("ignition (approx)", ig, cls_l, True),
                InteractionRegionBox("seat (approx)", seat, cls_l, True),
                InteractionRegionBox("rear_storage (approx)", rear, cls_l, True),
                InteractionRegionBox("wheel (approx)", (x1, y1 + 0.56 * h, x2, y2), cls_l, True),
            ]

        # Car / Truck / Bus approximate subdivisions
        return [
            InteractionRegionBox(
                "driver_door (approx)",
                (x1 + 0.18 * w, y1 + 0.30 * h, x1 + 0.52 * w, y1 + 0.88 * h),
                cls_l,
                True,
            ),
            InteractionRegionBox(
                "passenger_door (approx)",
                (x1 + 0.48 * w, y1 + 0.30 * h, x1 + 0.82 * w, y1 + 0.88 * h),
                cls_l,
                True,
            ),
            InteractionRegionBox(
                "window (approx)",
                (x1 + 0.15 * w, y1 + 0.08 * h, x1 + 0.85 * w, y1 + 0.44 * h),
                cls_l,
                True,
            ),
            InteractionRegionBox(
                "bonnet (approx)",
                (x1, y1 + 0.35 * h, x1 + 0.28 * w, y1 + 0.90 * h),
                cls_l,
                True,
            ),
            InteractionRegionBox(
                "boot (approx)",
                (x1 + 0.72 * w, y1 + 0.30 * h, x2, y1 + 0.90 * h),
                cls_l,
                True,
            ),
        ]

    def match_probes_to_regions(
        self,
        vehicle_bbox: BBox,
        vehicle_class: str,
        probes: list[tuple[str, tuple[float, float]]],
        heading_vx: float = 0.0,
        vehicle_id: int | None = None,
    ) -> list[RegionContactMatch]:
        """Rank closest approximate vehicle interaction regions for wrist/hip/body probe points."""
        regions = self.get_regions(
            vehicle_bbox=vehicle_bbox,
            vehicle_class=vehicle_class,
            heading_vx=heading_vx,
            vehicle_id=vehicle_id,
        )
        vw, vh = bbox_dimensions(vehicle_bbox)
        scale = max(24.0, math.hypot(vw, vh) * 0.35)

        matches: list[RegionContactMatch] = []
        for reg in regions:
            best_dist = float("inf")
            best_inside = False
            best_pt = (0.0, 0.0)
            best_name = ""
            for p_name, pt in probes:
                dist, inside = _point_to_box_distance(pt, reg.bbox)
                if dist < best_dist:
                    best_dist = dist
                    best_inside = inside
                    best_pt = pt
                    best_name = p_name
            norm_d = best_dist / scale
            is_joint = not (best_name == "person_center" or best_name.startswith("bbox_"))
            # Coarser bbox-only probes must fall inside the vehicle region to avoid
            # turning passive bystanders standing next to a vehicle into "physical contact".
            hit = best_inside or (is_joint and norm_d <= 0.65)
            if hit:
                matches.append(
                    RegionContactMatch(
                        region_name=reg.name,
                        distance_px=best_dist,
                        normalized_distance=norm_d,
                        inside_region=best_inside,
                        is_approximate=reg.is_approximate,
                        probe_point=best_pt,
                        probe_name=best_name,
                    )
                )

        matches.sort(key=lambda m: (not m.inside_region, m.distance_px))
        return matches
