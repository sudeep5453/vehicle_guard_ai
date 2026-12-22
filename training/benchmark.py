"""Benchmark FPS and latency across YOLO11n, YOLO11s, and the three spatial strategies."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from computer_vision.pipeline import SurveillancePipeline


def run_benchmark(video_path: Path, max_frames: int = 40) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for benchmark: {video_path}")

    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()

    results = {}
    for model_name in ("yolo11n.pt", "yolo11s.pt"):
        m_path = ROOT_DIR / "models" / model_name
        if not m_path.exists():
            continue
        for mode in ("fixed_2d", "adaptive_perspective", "depth_verification"):
            pipe = SurveillancePipeline(
                model_path=str(m_path),
                use_custom_if_available=False,
                spatial_mode=mode,
                depth_interval_frames=5,
            )
            t0 = time.perf_counter()
            for idx, fr in enumerate(frames):
                pipe.process_frame(
                    fr,
                    frame_index=idx,
                    timestamp_sec=idx / 25.0,
                    render_overlay=False,
                    emit_alerts=False,
                )
            elapsed = max(1e-4, time.perf_counter() - t0)
            fps = len(frames) / elapsed
            results[f"{model_name}:{mode}"] = {
                "model": model_name,
                "spatial_mode": mode,
                "frames": len(frames),
                "total_sec": round(elapsed, 3),
                "avg_fps": round(fps, 2),
                "avg_ms_per_frame": round((elapsed / len(frames)) * 1000.0, 2),
            }
            pipe.release()

    out_path = ROOT_DIR / "results" / "benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    demos = sorted((ROOT_DIR / "datasets" / "demo").glob("*.mp4"))
    if not demos:
        print("No demo video found in datasets/demo/.")
        sys.exit(1)
    run_benchmark(demos[0])
