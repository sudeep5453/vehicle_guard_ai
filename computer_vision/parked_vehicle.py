"""Identify parked vehicles via sustained low displacement over a configurable time window."""

from __future__ import annotations

import math

from computer_vision.geometry import bbox_diagonal
from computer_vision.types import TrackedObject


class ParkedVehicleDetector:
    """Determines whether tracked vehicles are stationary/parked based on real elapsed time."""

    def __init__(
        self,
        parked_window_sec: float = 4.0,
        max_displacement_ratio: float = 0.15,
        moving_exit_ratio: float = 0.25,
        min_observation_sec: float = 1.5,
    ) -> None:
        self.parked_window_sec = float(parked_window_sec)
        self.max_displacement_ratio = float(max_displacement_ratio)
        self.moving_exit_ratio = float(moving_exit_ratio)
        self.min_observation_sec = float(min_observation_sec)
        self._parked_since: dict[int, float] = {}

    def reset(self) -> None:
        self._parked_since.clear()

    def update(self, vehicles: list[TrackedObject], timestamp_sec: float) -> list[TrackedObject]:
        active_ids = {v.track_id for v in vehicles}
        for tid in list(self._parked_since.keys()):
            if tid not in active_ids:
                self._parked_since.pop(tid, None)

        for v in vehicles:
            if len(v.history) < 2:
                v.is_parked = False
                v.speed_px_per_sec = 0.0
                v.parked_duration_sec = 0.0
                continue

            cutoff = timestamp_sec - self.parked_window_sec
            window_pts = [pt for pt in v.history if pt[0] >= cutoff]
            if len(window_pts) < 2:
                window_pts = v.history[-min(len(v.history), 5):]

            t_start, x_start, y_start = window_pts[0]
            t_end, x_end, y_end = window_pts[-1]
            span_sec = max(1e-3, t_end - t_start)

            net_disp = math.hypot(x_end - x_start, y_end - y_start)
            diag = max(20.0, bbox_diagonal(v.bbox))
            disp_ratio = net_disp / diag

            # Also compute max excursion from window mean to catch oscillatory or jittery movement
            xs = [p[1] for p in window_pts]
            ys = [p[2] for p in window_pts]
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            max_excursion = max(math.hypot(x - mx, y - my) for x, y in zip(xs, ys))
            excursion_ratio = max_excursion / diag

            v.speed_px_per_sec = net_disp / span_sec

            total_obs_sec = max(0.0, v.history[-1][0] - v.history[0][0])
            was_parked = v.track_id in self._parked_since

            if was_parked:
                if disp_ratio > self.moving_exit_ratio or excursion_ratio > self.moving_exit_ratio:
                    self._parked_since.pop(v.track_id, None)
                    v.is_parked = False
                    v.movement_status = "moving"
                    v.parked_duration_sec = 0.0
                else:
                    v.is_parked = True
                    v.movement_status = "stationary"
                    v.parked_duration_sec = max(0.0, timestamp_sec - self._parked_since[v.track_id])
            else:
                effective_min_obs = min(self.min_observation_sec, self.parked_window_sec)
                if (
                    total_obs_sec >= effective_min_obs
                    and disp_ratio <= self.max_displacement_ratio
                    and excursion_ratio <= self.max_displacement_ratio
                ):
                    self._parked_since[v.track_id] = window_pts[0][0]
                    v.is_parked = True
                    v.movement_status = "stationary"
                    v.parked_duration_sec = max(0.0, timestamp_sec - window_pts[0][0])
                else:
                    v.is_parked = False
                    v.movement_status = "stationary" if disp_ratio <= 0.05 else "moving"
                    v.parked_duration_sec = 0.0

        return vehicles
