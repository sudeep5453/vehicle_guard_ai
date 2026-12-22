"""YOLO11 Pose keypoint extraction & multi-frame temporal posture/hand analysis."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from computer_vision.detector import resolve_device
from computer_vision.geometry import BBox, bbox_center, bbox_dimensions
from computer_vision.types import TrackedObject

logger = logging.getLogger(__name__)

# COCO 17-keypoint index mapping
KP_NAMES: dict[int, str] = {
    0: "nose",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
}

UPPER_BODY_KPS = (5, 6, 7, 8, 9, 10, 11, 12)
LOWER_BODY_KPS = (11, 12, 13, 14, 15, 16)


@dataclass
class PersonPoseSnapshot:
    timestamp_sec: float
    person_id: int
    keypoints: dict[str, tuple[float, float, float]]  # name -> (x, y, conf)
    pose_reliable: bool
    visible_upper_count: int
    visible_lower_count: int
    torso_tilt_deg: float | None = None
    torso_compression_ratio: float | None = None
    mean_confidence: float = 0.0

    def get_probe_points(self, fallback_bbox: BBox) -> list[tuple[str, tuple[float, float]]]:
        """Return reliable wrist/elbow/hip/ankle points, falling back to bbox extremities if occluded."""
        pts: list[tuple[str, tuple[float, float]]] = []
        for k in ("left_wrist", "right_wrist", "left_elbow", "right_elbow", "left_hip", "right_hip"):
            kp = self.keypoints.get(k)
            if kp and kp[2] > 0.25:
                pts.append((k, (kp[0], kp[1])))
        if not pts:
            x1, y1, x2, y2 = fallback_bbox
            cx, cy = bbox_center(fallback_bbox)
            pts.extend([("bbox_center", (cx, cy)), ("bbox_mid_left", (x1, y1 + 0.42 * (y2 - y1))), ("bbox_mid_right", (x2, y1 + 0.42 * (y2 - y1)))])
        return pts

    def to_feature_vector(self, bbox: BBox) -> np.ndarray:
        """Convert 17x(x,y,conf) normalized to person bbox into a fixed 38-dim feature vector."""
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        vec = np.zeros(38, dtype=np.float32)
        for idx, name in enumerate(
            (
                "left_shoulder",
                "right_shoulder",
                "left_elbow",
                "right_elbow",
                "left_wrist",
                "right_wrist",
                "left_hip",
                "right_hip",
                "left_knee",
                "right_knee",
                "left_ankle",
                "right_ankle",
            )
        ):
            kp = self.keypoints.get(name)
            if kp:
                vec[idx * 3 + 0] = (kp[0] - x1) / w
                vec[idx * 3 + 1] = (kp[1] - y1) / h
                vec[idx * 3 + 2] = kp[2]
        vec[36] = min(1.0, (self.torso_tilt_deg or 0.0) / 90.0)
        vec[37] = float(self.torso_compression_ratio or 1.0)
        return vec


@dataclass
class TemporalPoseCues:
    person_id: int
    pose_reliable: bool
    observation_frames: int
    window_sec: float
    cues: list[str] = field(default_factory=list)
    repeated_hand_movement: bool = False
    reaching_toward_vehicle: bool = False
    bending_toward_vehicle: bool = False
    mounting_or_sitting: bool = False
    wrist_motion_energy: float = 0.0
    uncertain_keypoints: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "pose_reliable": self.pose_reliable,
            "observation_frames": self.observation_frames,
            "window_sec": round(self.window_sec, 2),
            "cues": list(self.cues),
            "repeated_hand_movement": self.repeated_hand_movement,
            "reaching_toward_vehicle": self.reaching_toward_vehicle,
            "bending_toward_vehicle": self.bending_toward_vehicle,
            "mounting_or_sitting": self.mounting_or_sitting,
            "wrist_motion_energy": round(self.wrist_motion_energy, 2),
            "uncertain_keypoints": self.uncertain_keypoints,
        }


class YOLO11PoseAnalyzer:
    """Selective YOLO11-Pose estimator and multi-frame keypoint sequence analyzer."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n-pose.pt",
        device: str = "auto",
        min_kp_confidence: float = 0.35,
        enabled: bool = True,
        history_len: int = 36,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = resolve_device(device)
        self.min_kp_confidence = float(min_kp_confidence)
        self.enabled = bool(enabled)
        self.history_len = max(8, int(history_len))

        self._model = None
        self._load_error: str | None = None
        self._history: dict[int, deque[PersonPoseSnapshot]] = {}
        self.last_inference_ms: float = 0.0

    def reset(self) -> None:
        self._history.clear()

    def ensure_loaded(self) -> bool:
        if not self.enabled:
            return False
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from ultralytics import YOLO

            if not self.model_path.exists():
                self._load_error = f"Pose weights not found at {self.model_path}"
                logger.warning(self._load_error)
                return False
            self._model = YOLO(str(self.model_path))
            logger.info("Loaded YOLO11 Pose model '%s' on device='%s'", self.model_path, self.device)
            return True
        except Exception as exc:
            self._load_error = f"Failed loading pose model: {exc}"
            logger.warning(self._load_error)
            return False

    @property
    def model_available(self) -> bool:
        return self.enabled and (self._model is not None or self.model_path.exists())

    def _compute_geometry(self, kp_dict: dict[str, tuple[float, float, float]], bbox: BBox) -> tuple[float | None, float | None]:
        _, bh = bbox_dimensions(bbox)
        ls = kp_dict.get("left_shoulder")
        rs = kp_dict.get("right_shoulder")
        lh = kp_dict.get("left_hip")
        rh = kp_dict.get("right_hip")
        shoulders = [p for p in (ls, rs) if p and p[2] >= self.min_kp_confidence]
        hips = [p for p in (lh, rh) if p and p[2] >= self.min_kp_confidence]
        if not shoulders or not hips:
            return None, None
        sx = sum(p[0] for p in shoulders) / len(shoulders)
        sy = sum(p[1] for p in shoulders) / len(shoulders)
        hx = sum(p[0] for p in hips) / len(hips)
        hy = sum(p[1] for p in hips) / len(hips)
        dx = abs(sx - hx)
        dy = max(1.0, hy - sy)
        tilt_deg = math.degrees(math.atan2(dx, dy))
        comp_ratio = (hy - sy) / max(10.0, bh)
        return tilt_deg, comp_ratio

    def build_snapshot_from_raw(
        self,
        person_id: int,
        bbox: BBox,
        timestamp_sec: float,
        raw_keypoints: dict[str, tuple[float, float, float]] | None = None,
    ) -> PersonPoseSnapshot:
        """Register explicit or model-extracted keypoints into multi-frame person history."""
        kps = raw_keypoints or {}
        vis_upper = sum(1 for idx in UPPER_BODY_KPS if kps.get(KP_NAMES[idx], (0, 0, 0))[2] >= self.min_kp_confidence)
        vis_lower = sum(1 for idx in LOWER_BODY_KPS if kps.get(KP_NAMES[idx], (0, 0, 0))[2] >= self.min_kp_confidence)
        confs = [v[2] for v in kps.values() if v[2] > 0.0]
        mean_c = sum(confs) / len(confs) if confs else 0.0
        tilt, comp = self._compute_geometry(kps, bbox)
        reliable = vis_upper >= 4 and mean_c >= self.min_kp_confidence

        snap = PersonPoseSnapshot(
            timestamp_sec=timestamp_sec,
            person_id=person_id,
            keypoints=kps,
            pose_reliable=reliable,
            visible_upper_count=vis_upper,
            visible_lower_count=vis_lower,
            torso_tilt_deg=tilt,
            torso_compression_ratio=comp,
            mean_confidence=mean_c,
        )
        dq = self._history.setdefault(person_id, deque(maxlen=self.history_len))
        dq.append(snap)
        return snap

    def extract_selective(
        self,
        frame_bgr: np.ndarray,
        persons: list[TrackedObject],
        vehicles: list[TrackedObject],
        timestamp_sec: float,
        override_keypoints: dict[int, dict[str, tuple[float, float, float]]] | None = None,
    ) -> dict[int, PersonPoseSnapshot]:
        """Run YOLO11-Pose selectively only on persons near monitored vehicles to save CPU."""
        results_by_pid: dict[int, PersonPoseSnapshot] = {}

        # Remove expired person tracks
        active_pids = {p.track_id for p in persons}
        for stale_pid in [pid for pid in self._history if pid not in active_pids]:
            self._history.pop(stale_pid, None)

        if not persons:
            return results_by_pid

        # Determine which persons warrant selective pose extraction (near any vehicle)
        candidates: list[TrackedObject] = []
        for p in persons:
            if override_keypoints and p.track_id in override_keypoints:
                results_by_pid[p.track_id] = self.build_snapshot_from_raw(
                    p.track_id, p.bbox, timestamp_sec, override_keypoints[p.track_id]
                )
                continue
            pcx, pcy = bbox_center(p.bbox)
            pw, ph = bbox_dimensions(p.bbox)
            near_any = False
            for v in vehicles:
                vw, vh = bbox_dimensions(v.bbox)
                vx1, vy1, vx2, vy2 = v.bbox
                margin = max(ph * 1.4, max(vw, vh) * 0.9, 90.0)
                if (vx1 - margin) <= pcx <= (vx2 + margin) and (vy1 - margin) <= pcy <= (vy2 + margin):
                    near_any = True
                    break
            if near_any:
                candidates.append(p)

        if not candidates or not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return results_by_pid

        if not self.ensure_loaded():
            for p in candidates:
                results_by_pid[p.track_id] = self.build_snapshot_from_raw(p.track_id, p.bbox, timestamp_sec, {})
            return results_by_pid

        import time

        h_img, w_img = frame_bgr.shape[:2]
        t0 = time.perf_counter()

        # Run padded crop inference per nearby candidate (small crops -> fast CPU inference, high keypoint resolution)
        for p in candidates:
            x1, y1, x2, y2 = p.bbox
            bw, bh = bbox_dimensions(p.bbox)
            pad_x, pad_y = 0.25 * bw, 0.20 * bh
            cx1 = int(max(0, math.floor(x1 - pad_x)))
            cy1 = int(max(0, math.floor(y1 - pad_y)))
            cx2 = int(min(w_img, math.ceil(x2 + pad_x)))
            cy2 = int(min(h_img, math.ceil(y2 + pad_y)))
            if (cx2 - cx1) < 20 or (cy2 - cy1) < 20:
                results_by_pid[p.track_id] = self.build_snapshot_from_raw(p.track_id, p.bbox, timestamp_sec, {})
                continue

            crop = frame_bgr[cy1:cy2, cx1:cx2]
            try:
                res = self._model.predict(
                    source=crop,
                    conf=0.25,
                    imgsz=256,
                    device=self.device,
                    verbose=False,
                )
            except Exception:
                results_by_pid[p.track_id] = self.build_snapshot_from_raw(p.track_id, p.bbox, timestamp_sec, {})
                continue

            kp_map: dict[str, tuple[float, float, float]] = {}
            if res and res[0].keypoints is not None and len(res[0].keypoints.data) > 0:
                # Choose detection closest to crop center
                kpts_tensor = res[0].keypoints.data.cpu().numpy()
                boxes_tensor = res[0].boxes.xyxy.cpu().numpy() if res[0].boxes is not None else None
                best_i = 0
                if boxes_tensor is not None and len(boxes_tensor) > 1:
                    crop_cx, crop_cy = 0.5 * (cx2 - cx1), 0.5 * (cy2 - cy1)
                    best_d = float("inf")
                    for i, b in enumerate(boxes_tensor):
                        d = math.hypot(0.5 * (b[0] + b[2]) - crop_cx, 0.5 * (b[1] + b[3]) - crop_cy)
                        if d < best_d:
                            best_d = d
                            best_i = i

                pts_arr = kpts_tensor[best_i]  # [17, 3] (x, y, conf)
                for kp_idx, kp_name in KP_NAMES.items():
                    if kp_idx < len(pts_arr):
                        kx, ky, kc = float(pts_arr[kp_idx][0]), float(pts_arr[kp_idx][1]), float(pts_arr[kp_idx][2])
                        if kc > 0.05:
                            kp_map[kp_name] = (kx + cx1, ky + cy1, kc)

            results_by_pid[p.track_id] = self.build_snapshot_from_raw(p.track_id, p.bbox, timestamp_sec, kp_map)

        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return results_by_pid

    def analyze_temporal_cues(
        self,
        person: TrackedObject,
        target_vehicle: TrackedObject | None = None,
        window_sec: float = 4.0,
    ) -> TemporalPoseCues:
        """Evaluate multi-frame pose sequence (never single-frame) relative to optional target vehicle."""
        hist = list(self._history.get(person.track_id, ()))
        if not hist:
            return TemporalPoseCues(
                person_id=person.track_id,
                pose_reliable=False,
                observation_frames=0,
                window_sec=0.0,
                cues=["uncertain_low_pose_confidence"],
                uncertain_keypoints=True,
            )

        latest_ts = hist[-1].timestamp_sec
        recent = [s for s in hist if (latest_ts - s.timestamp_sec) <= window_sec]
        if len(recent) < 3:
            # Multi-frame rule: do NOT infer actions from fewer than 3 pose observations
            return TemporalPoseCues(
                person_id=person.track_id,
                pose_reliable=False,
                observation_frames=len(recent),
                window_sec=(recent[-1].timestamp_sec - recent[0].timestamp_sec) if len(recent) >= 2 else 0.0,
                cues=["insufficient_temporal_pose_frames"],
                uncertain_keypoints=not hist[-1].pose_reliable,
            )

        reliable_snaps = [s for s in recent if s.pose_reliable]
        pose_reliable = len(reliable_snaps) >= max(2, len(recent) // 2)
        span = max(0.0, recent[-1].timestamp_sec - recent[0].timestamp_sec)

        if not pose_reliable:
            return TemporalPoseCues(
                person_id=person.track_id,
                pose_reliable=False,
                observation_frames=len(recent),
                window_sec=span,
                cues=["uncertain_low_pose_confidence"],
                uncertain_keypoints=True,
            )

        _, ph = bbox_dimensions(person.bbox)
        norm_scale = max(20.0, ph)
        cues: list[str] = []

        # 1. Wrist oscillation / repeated hand motion relative to shoulders
        wrist_deltas: list[float] = []
        for wrist_k, sh_k in (("left_wrist", "left_shoulder"), ("right_wrist", "right_shoulder")):
            rel_pts: list[tuple[float, float]] = []
            for s in reliable_snaps:
                wkp = s.keypoints.get(wrist_k)
                skp = s.keypoints.get(sh_k)
                if wkp and skp and wkp[2] >= self.min_kp_confidence and skp[2] >= self.min_kp_confidence:
                    rel_pts.append((wkp[0] - skp[0], wkp[1] - skp[1]))
            if len(rel_pts) >= 3:
                path_len = sum(
                    math.hypot(rel_pts[i][0] - rel_pts[i - 1][0], rel_pts[i][1] - rel_pts[i - 1][1])
                    for i in range(1, len(rel_pts))
                )
                wrist_deltas.append(path_len / norm_scale)

        wrist_motion_energy = max(wrist_deltas, default=0.0)
        repeated_hand_movement = wrist_motion_energy >= 0.45 and span >= 0.4
        if repeated_hand_movement:
            cues.append("repeated_hand_movement")

        # 2. Bending toward vehicle (sustained forward lean or torso height compression)
        tilts = [s.torso_tilt_deg for s in reliable_snaps if s.torso_tilt_deg is not None]
        comps = [s.torso_compression_ratio for s in reliable_snaps if s.torso_compression_ratio is not None]
        bending = (len(tilts) >= 2 and (sum(tilts) / len(tilts)) >= 22.0) or (
            len(comps) >= 2 and (sum(comps) / len(comps)) <= 0.25
        )
        if bending:
            cues.append("bending_toward_vehicle")

        # 3. Reaching toward target vehicle & mounting/sitting relative to target bbox
        reaching = False
        mounting = False
        if target_vehicle is not None:
            vx1, vy1, vx2, vy2 = target_vehicle.bbox
            vcx, vcy = bbox_center(target_vehicle.bbox)
            vw, vh = bbox_dimensions(target_vehicle.bbox)
            reach_hits = 0
            mount_hits = 0
            for s in reliable_snaps:
                # Reaching: wrist closer horizontally to vehicle than torso & inside/near vehicle box
                sh_xs = [s.keypoints[k][0] for k in ("left_shoulder", "right_shoulder") if k in s.keypoints and s.keypoints[k][2] >= self.min_kp_confidence]
                sh_cx = sum(sh_xs) / len(sh_xs) if sh_xs else bbox_center(person.bbox)[0]
                for wk in ("left_wrist", "right_wrist"):
                    wkp = s.keypoints.get(wk)
                    if not wkp or wkp[2] < self.min_kp_confidence:
                        continue
                    inside_vx = (vx1 - 0.15 * vw) <= wkp[0] <= (vx2 + 0.15 * vw)
                    inside_vy = (vy1 - 0.10 * vh) <= wkp[1] <= (vy2 + 0.10 * vh)
                    extends_toward = abs(wkp[0] - vcx) < abs(sh_cx - vcx) + 8.0
                    if inside_vx and inside_vy and extends_toward:
                        reach_hits += 1
                        break

                # Mounting / sitting: hip midpoint sits vertically within seat band of motorcycle/bicycle
                hip_pts = [s.keypoints[k] for k in ("left_hip", "right_hip") if k in s.keypoints and s.keypoints[k][2] >= self.min_kp_confidence]
                if hip_pts and target_vehicle.class_name in ("motorcycle", "bicycle"):
                    hx = sum(h[0] for h in hip_pts) / len(hip_pts)
                    hy = sum(h[1] for h in hip_pts) / len(hip_pts)
                    if (vx1 - 0.10 * vw) <= hx <= (vx2 + 0.10 * vw) and (vy1 - 0.25 * vh) <= hy <= (vy1 + 0.65 * vh):
                        mount_hits += 1

            if reach_hits >= max(2, len(reliable_snaps) // 2):
                reaching = True
                cues.append("reaching_toward_vehicle")
            if mount_hits >= max(2, len(reliable_snaps) // 2):
                mounting = True
                cues.append("sitting_or_mounting_motorcycle")

        return TemporalPoseCues(
            person_id=person.track_id,
            pose_reliable=True,
            observation_frames=len(recent),
            window_sec=span,
            cues=cues,
            repeated_hand_movement=repeated_hand_movement,
            reaching_toward_vehicle=reaching,
            bending_toward_vehicle=bending,
            mounting_or_sitting=mounting,
            wrist_motion_energy=wrist_motion_energy,
            uncertain_keypoints=False,
        )

    def get_feature_sequence(self, person: TrackedObject, seq_len: int = 16) -> np.ndarray | None:
        """Return padded/sampled temporal pose feature array [T, 38] for action classification."""
        hist = list(self._history.get(person.track_id, ()))
        if len(hist) < 4:
            return None
        feats = [s.to_feature_vector(person.bbox) for s in hist[-seq_len:]]
        return np.stack(feats, axis=0)
