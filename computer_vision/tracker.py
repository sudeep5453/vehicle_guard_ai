"""ByteTrack primary multi-object tracker with StrongSORT & OC-SORT inspired enhancements.

Implemented components:
- ByteTrack two-stage association: high-confidence detections matched first, followed by
  low-confidence detection recovery for occluded objects.
- Constant-velocity 8-state Kalman filter (cx, cy, aspect_ratio, height, velocities) with
  real elapsed time step `dt`.
- StrongSORT-inspired appearance association: normalized HSV color histogram descriptor with
  exponential moving average (EMA) gallery update and appearance-motion cost fusion.
- OC-SORT-inspired observation-centric recovery (OCR) & velocity-direction consistency:
  retains last true observation coordinates and interpolates linear observation gaps during
  occlusion to prevent Kalman velocity drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from computer_vision.geometry import bbox_center, compute_iou_matrix
from computer_vision.types import (
    PERSON_CLASS_ID,
    Detection,
    TrackedObject,
)


def _bbox_to_z(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float32)


def _x_to_bbox(x: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, a, h = float(x[0]), float(x[1]), max(0.1, float(x[2])), max(2.0, float(x[3]))
    w = a * h
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


def _extract_appearance_feature(
    frame: np.ndarray | None, bbox: tuple[float, float, float, float]
) -> np.ndarray | None:
    if frame is None or frame.size == 0:
        return None
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    ix1 = max(0, min(w_img - 1, int(round(x1))))
    iy1 = max(0, min(h_img - 1, int(round(y1))))
    ix2 = max(ix1 + 1, min(w_img, int(round(x2))))
    iy2 = max(iy1 + 1, min(h_img, int(round(y2))))
    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist))
    if norm < 1e-6:
        return None
    return (hist / norm).astype(np.float32)


def _cosine_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.5
    sim = float(np.dot(a, b))
    return max(0.0, min(1.0, 1.0 - sim))


class KalmanBoxTracker:
    """8-state constant-velocity Kalman filter for bounding boxes."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        self.x = np.zeros(8, dtype=np.float32)
        self.x[:4] = _bbox_to_z(bbox)

        self.P = np.eye(8, dtype=np.float32) * 10.0
        self.P[4:, 4:] *= 100.0

        self.H = np.zeros((4, 8), dtype=np.float32)
        np.fill_diagonal(self.H, 1.0)

        self.R = np.diag([1.0, 1.0, 0.05, 1.0]).astype(np.float32)

    def predict(self, dt: float) -> tuple[float, float, float, float]:
        dt_clamped = max(1e-3, min(1.0, float(dt)))
        F = np.eye(8, dtype=np.float32)
        F[0, 4] = dt_clamped
        F[1, 5] = dt_clamped
        F[2, 6] = dt_clamped
        F[3, 7] = dt_clamped

        # Scale process noise with bbox height and dt
        h_scale = max(10.0, float(self.x[3]))
        q_pos = (0.04 * h_scale) ** 2 * dt_clamped
        q_vel = (0.12 * h_scale) ** 2 * dt_clamped
        Q = np.diag([q_pos, q_pos, 1e-3, q_pos, q_vel, q_vel, 1e-4, q_vel]).astype(np.float32)

        self.x = F @ self.x
        if self.x[3] + self.x[7] <= 0:
            self.x[7] = 0.0
        self.x[2] = max(0.15, min(6.0, float(self.x[2])))
        self.x[3] = max(4.0, float(self.x[3]))
        self.P = F @ self.P @ F.T + Q
        return _x_to_bbox(self.x)

    def update(self, bbox: tuple[float, float, float, float]) -> None:
        z = _bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(8, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P


@dataclass
class _InternalTrack:
    track_id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    kf: KalmanBoxTracker
    first_seen_ts: float
    last_timestamp: float
    last_obs_bbox: tuple[float, float, float, float]
    last_obs_timestamp: float
    state: str = "tentative"  # tentative | active | lost
    hits: int = 1
    age_frames: int = 1
    time_since_update_sec: float = 0.0
    velocity: tuple[float, float] = (0.0, 0.0)
    appearance: np.ndarray | None = None
    recovered_from_occlusion: bool = False
    history: list[tuple[float, float, float]] = field(default_factory=list)


class SurveillanceTracker:
    """ByteTrack + StrongSORT/OC-SORT-inspired multi-object tracker."""

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.40,
        match_thresh: float = 0.70,
        low_match_thresh: float = 0.55,
        max_time_lost_sec: float = 2.5,
        appearance_weight: float = 0.25,
        ema_alpha: float = 0.85,
        min_hits: int = 2,
        history_len: int = 180,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.low_match_thresh = float(low_match_thresh)
        self.max_time_lost_sec = float(max_time_lost_sec)
        self.appearance_weight = float(appearance_weight)
        self.ema_alpha = float(ema_alpha)
        self.min_hits = int(min_hits)
        self.history_len = int(history_len)

        self._next_id = 1
        self._tracks: list[_InternalTrack] = []
        self._last_timestamp: float | None = None
        self._seen_vehicle_ids: set[int] = set()
        self._seen_person_ids: set[int] = set()

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._last_timestamp = None
        self._seen_vehicle_ids.clear()
        self._seen_person_ids.clear()

    @property
    def unique_vehicle_count(self) -> int:
        return len(self._seen_vehicle_ids)

    @property
    def unique_person_count(self) -> int:
        return len(self._seen_person_ids)

    def _same_category_group(self, cls_a: int, cls_b: int) -> bool:
        return (cls_a == PERSON_CLASS_ID) == (cls_b == PERSON_CLASS_ID)

    def _associate(
        self,
        tracks: list[_InternalTrack],
        detections: list[Detection],
        det_features: list[np.ndarray | None],
        max_cost_distance: float,
        use_appearance: bool = True,
        use_direction_cost: bool = False,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        t_boxes = [t.bbox for t in tracks]
        d_boxes = [d.bbox for d in detections]
        ious = compute_iou_matrix(t_boxes, d_boxes)

        cost = np.full((len(tracks), len(detections)), 1e5, dtype=np.float32)

        for i, trk in enumerate(tracks):
            t_cx, t_cy = bbox_center(trk.bbox)
            vx, vy = trk.velocity
            v_norm = math.hypot(vx, vy)
            for j, det in enumerate(detections):
                if not self._same_category_group(trk.class_id, det.class_id):
                    continue

                iou = float(ious[i, j])
                iou_dist = 1.0 - iou
                if iou_dist > max_cost_distance and not use_direction_cost:
                    continue

                total_cost = iou_dist
                if use_appearance and self.appearance_weight > 0.0:
                    app_dist = _cosine_distance(trk.appearance, det_features[j])
                    total_cost = (1.0 - self.appearance_weight) * iou_dist + self.appearance_weight * app_dist

                # OC-SORT-inspired velocity-direction consistency bonus/penalty for recovery
                if use_direction_cost:
                    d_cx, d_cy = bbox_center(det.bbox)
                    lox, loy = bbox_center(trk.last_obs_bbox)
                    dx, dy = d_cx - lox, d_cy - loy
                    d_norm = math.hypot(dx, dy)
                    dir_penalty = 0.0
                    if v_norm > 5.0 and d_norm > 5.0:
                        cos_sim = (vx * dx + vy * dy) / (v_norm * d_norm)
                        dir_penalty = 0.15 * (1.0 - max(-1.0, min(1.0, cos_sim)))
                    # Allow recovery if IoU > 0.12 or centers are within 1.5x bbox height
                    h_scale = max(20.0, trk.bbox[3] - trk.bbox[1])
                    center_dist = math.hypot(d_cx - t_cx, d_cy - t_cy)
                    if iou < 0.10 and center_dist > 1.5 * h_scale:
                        continue
                    total_cost = min(iou_dist, center_dist / (2.0 * h_scale)) + dir_penalty

                # Small preference for identical vehicle subclass (car vs truck)
                if trk.class_id != det.class_id:
                    total_cost += 0.08

                if total_cost <= max_cost_distance:
                    cost[i, j] = total_cost

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= max_cost_distance:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(detections)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _update_track(
        self,
        trk: _InternalTrack,
        det: Detection,
        feat: np.ndarray | None,
        timestamp_sec: float,
    ) -> None:
        # OC-SORT-inspired virtual trajectory interpolation when recovering from brief occlusion
        prev_obs_cx, prev_obs_cy = bbox_center(trk.last_obs_bbox)
        new_cx, new_cy = bbox_center(det.bbox)
        gap_sec = max(1e-3, timestamp_sec - trk.last_obs_timestamp)

        if trk.state == "lost" and gap_sec > 0.05:
            # Interpolate intermediate observation centers to stabilize Kalman update
            steps = min(5, max(1, int(gap_sec * 10)))
            x1_a, y1_a, x2_a, y2_a = trk.last_obs_bbox
            x1_b, y1_b, x2_b, y2_b = det.bbox
            for s in range(1, steps):
                alpha = s / (steps + 1)
                interp_box = (
                    x1_a + alpha * (x1_b - x1_a),
                    y1_a + alpha * (y1_b - y1_a),
                    x2_a + alpha * (x2_b - x2_a),
                    y2_a + alpha * (y2_b - y2_a),
                )
                trk.kf.predict(gap_sec / steps)
                trk.kf.update(interp_box)

        trk.kf.update(det.bbox)
        trk.bbox = det.bbox
        trk.confidence = det.confidence
        trk.class_id = det.class_id
        trk.class_name = det.class_name
        trk.velocity = ((new_cx - prev_obs_cx) / gap_sec, (new_cy - prev_obs_cy) / gap_sec)
        trk.last_obs_bbox = det.bbox
        trk.last_obs_timestamp = timestamp_sec
        trk.last_timestamp = timestamp_sec
        trk.time_since_update_sec = 0.0
        trk.hits += 1
        if trk.hits >= self.min_hits:
            trk.state = "active"
        elif trk.state == "lost":
            trk.state = "active"
            trk.recovered_from_occlusion = True

        if feat is not None:
            if trk.appearance is None:
                trk.appearance = feat
            else:
                blended = self.ema_alpha * trk.appearance + (1.0 - self.ema_alpha) * feat
                norm = float(np.linalg.norm(blended))
                trk.appearance = (blended / norm).astype(np.float32) if norm > 1e-6 else feat

        trk.history.append((timestamp_sec, new_cx, new_cy))
        if len(trk.history) > self.history_len:
            trk.history.pop(0)

    def update(
        self,
        detections: list[Detection],
        timestamp_sec: float,
        frame: np.ndarray | None = None,
    ) -> list[TrackedObject]:
        dt = (
            max(1e-3, timestamp_sec - self._last_timestamp)
            if self._last_timestamp is not None
            else (1.0 / 30.0)
        )
        self._last_timestamp = timestamp_sec

        # Step 1: Kalman predict all existing tracks
        for trk in self._tracks:
            trk.bbox = trk.kf.predict(dt)
            trk.age_frames += 1
            trk.time_since_update_sec += dt

        # Step 2: Partition detections per ByteTrack (high vs low confidence)
        high_dets: list[Detection] = []
        low_dets: list[Detection] = []
        for det in detections:
            if det.confidence >= self.track_high_thresh:
                high_dets.append(det)
            elif det.confidence >= self.track_low_thresh:
                low_dets.append(det)

        high_feats = [_extract_appearance_feature(frame, d.bbox) for d in high_dets]
        low_feats = [None for _ in low_dets]

        active_tracks = [t for t in self._tracks if t.state == "active"]
        tentative_tracks = [t for t in self._tracks if t.state == "tentative"]
        lost_tracks = [t for t in self._tracks if t.state == "lost"]

        # Step 3: Stage 1 ByteTrack - match active tracks with high-confidence detections
        m1, unm_active_idx, unm_high_idx = self._associate(
            active_tracks, high_dets, high_feats, max_cost_distance=self.match_thresh, use_appearance=True
        )
        for ti, di in m1:
            self._update_track(active_tracks[ti], high_dets[di], high_feats[di], timestamp_sec)

        # Step 4: Stage 2 ByteTrack - match remaining active tracks with low-confidence detections
        rem_active = [active_tracks[i] for i in unm_active_idx]
        m2, unm_active2_idx, _ = self._associate(
            rem_active, low_dets, low_feats, max_cost_distance=self.low_match_thresh, use_appearance=False
        )
        for ti, di in m2:
            self._update_track(rem_active[ti], low_dets[di], None, timestamp_sec)
        for ti in unm_active2_idx:
            rem_active[ti].state = "lost"

        # Step 5: Match remaining high detections against tentative tracks
        rem_high_dets = [high_dets[i] for i in unm_high_idx]
        rem_high_feats = [high_feats[i] for i in unm_high_idx]
        m3, unm_tent_idx, unm_high2_idx = self._associate(
            tentative_tracks, rem_high_dets, rem_high_feats, max_cost_distance=self.match_thresh, use_appearance=True
        )
        for ti, di in m3:
            self._update_track(tentative_tracks[ti], rem_high_dets[di], rem_high_feats[di], timestamp_sec)

        # Remove unmatched tentative tracks immediately if stale
        stale_tentative_ids = {tentative_tracks[i].track_id for i in unm_tent_idx}

        # Step 6: OC-SORT-inspired recovery against lost tracks
        rem_high_dets2 = [rem_high_dets[i] for i in unm_high2_idx]
        rem_high_feats2 = [rem_high_feats[i] for i in unm_high2_idx]
        m4, _, unm_high3_idx = self._associate(
            lost_tracks,
            rem_high_dets2,
            rem_high_feats2,
            max_cost_distance=0.80,
            use_appearance=True,
            use_direction_cost=True,
        )
        for ti, di in m4:
            self._update_track(lost_tracks[ti], rem_high_dets2[di], rem_high_feats2[di], timestamp_sec)

        # Step 7: Spawn new tracks for unmatched high-confidence detections
        for di in unm_high3_idx:
            det = rem_high_dets2[di]
            if det.confidence < self.new_track_thresh:
                continue
            cx, cy = bbox_center(det.bbox)
            new_trk = _InternalTrack(
                track_id=self._next_id,
                class_id=det.class_id,
                class_name=det.class_name,
                bbox=det.bbox,
                confidence=det.confidence,
                kf=KalmanBoxTracker(det.bbox),
                first_seen_ts=timestamp_sec,
                last_timestamp=timestamp_sec,
                last_obs_bbox=det.bbox,
                last_obs_timestamp=timestamp_sec,
                state="active" if self.min_hits <= 1 else "tentative",
                hits=1,
                appearance=rem_high_feats2[di],
                history=[(timestamp_sec, cx, cy)],
            )
            self._next_id += 1
            self._tracks.append(new_trk)

        # Step 8: Prune dead lost tracks & stale tentative tracks
        self._tracks = [
            t
            for t in self._tracks
            if t.track_id not in stale_tentative_ids
            and not (t.state == "lost" and t.time_since_update_sec > self.max_time_lost_sec)
        ]

        # Return active tracks (and newly detected tracks if min_hits == 1 or hits >= min_hits)
        outputs: list[TrackedObject] = []
        for t in self._tracks:
            if t.state != "active":
                continue
            if t.class_id == PERSON_CLASS_ID:
                self._seen_person_ids.add(t.track_id)
            else:
                self._seen_vehicle_ids.add(t.track_id)
            outputs.append(
                TrackedObject(
                    track_id=t.track_id,
                    class_id=t.class_id,
                    class_name=t.class_name,
                    bbox=t.bbox,
                    confidence=t.confidence,
                    is_confirmed=True,
                    first_seen_ts=t.first_seen_ts,
                    last_seen_ts=t.last_obs_timestamp,
                    visible_duration_sec=max(0.0, t.last_obs_timestamp - t.first_seen_ts),
                    age_frames=t.age_frames,
                    time_since_update_sec=t.time_since_update_sec,
                    recovered_from_occlusion=t.recovered_from_occlusion,
                    history=list(t.history),
                    velocity=t.velocity,
                    appearance=t.appearance,
                )
            )
        return outputs
