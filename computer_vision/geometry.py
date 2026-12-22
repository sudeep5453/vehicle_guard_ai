"""Shared 2D and ground-plane geometry helpers for bounding boxes and spatial checks."""

from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

BBox = tuple[float, float, float, float]


def bbox_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def ground_contact_point(bbox: BBox) -> tuple[float, float]:
    """Return bottom-center (ground contact) coordinates (cx, y2)."""
    x1, _, x2, y2 = bbox
    return (0.5 * (x1 + x2), float(y2))


def bbox_dimensions(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (max(1.0, x2 - x1), max(1.0, y2 - y1))


def bbox_diagonal(bbox: BBox) -> float:
    w, h = bbox_dimensions(bbox)
    return math.hypot(w, h)


def euclidean_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def point_to_box_footprint_distance(
    point: tuple[float, float],
    vehicle_bbox: BBox,
    footprint_height_ratio: float = 0.22,
) -> float:
    """Compute shortest 2D Euclidean distance from a foot point to a vehicle's lower ground footprint.

    A parked vehicle occupies width [x1, x2] and ground contact strip [y2 - h*r, y2].
    Measuring to this footprint avoids penalizing wide foreground cars when someone
    stands next to a front/rear bumper or side door rather than the center axis.
    """
    px, py = point
    vx1, vy1, vx2, vy2 = vehicle_bbox
    vh = max(1.0, vy2 - vy1)
    foot_top = max(vy1, vy2 - vh * footprint_height_ratio)

    cx = min(max(px, vx1), vx2)
    cy = min(max(py, foot_top), vy2)
    return math.hypot(px - cx, py - cy)


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def compute_iou_matrix(boxes_a: list[BBox], boxes_b: list[BBox]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / np.maximum(union, 1e-6), 0.0).astype(np.float32)


def build_ground_homography(
    image_points: Iterable[tuple[float, float]],
    world_points: Iterable[tuple[float, float]],
) -> np.ndarray | None:
    """Compute a 3x3 ground-plane homography matrix from >= 4 corresponding points."""
    src = np.asarray(list(image_points), dtype=np.float32)
    dst = np.asarray(list(world_points), dtype=np.float32)
    if len(src) < 4 or len(src) != len(dst):
        return None
    matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return matrix


def project_point_homography(
    point: tuple[float, float], homography: np.ndarray
) -> tuple[float, float]:
    pts = np.array([[[point[0], point[1]]]], dtype=np.float32)
    projected = cv2.perspectiveTransform(pts, homography)
    return (float(projected[0, 0, 0]), float(projected[0, 0, 1]))
