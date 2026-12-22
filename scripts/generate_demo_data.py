"""Generate demonstration data & ensure a ready-to-run parking lot sample video in datasets/demo/.

Distinguishes synthetic demonstration data clearly (`annotation_origin='synthetic_demo'`)
and prioritizes real surveillance clips when downloaded into datasets/raw/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from computer_vision.video_processor import BrowserCompatibleVideoWriter

DEMO_DIR = ROOT_DIR / "datasets" / "demo"
RAW_DIR = ROOT_DIR / "datasets" / "raw"


def build_demo_video_from_real_or_synthetic() -> Path:
    """Create datasets/demo/parking_lot_demo.mp4 (H.264) for immediate Live Detection & Depth Analysis."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    out_video = DEMO_DIR / "parking_lot_demo.mp4"

    # Prefer real downloaded MEVA / VIRAT surveillance video if available
    real_candidates = (
        sorted((RAW_DIR / "VIRAT").glob("*.mp4"))
        + sorted((RAW_DIR / "MEVA").glob("*.avi"))
        + sorted(p for p in DEMO_DIR.glob("*.mp4") if p.name != "parking_lot_demo.mp4")
    )
    if real_candidates:
        src = real_candidates[0]
        cap = cv2.VideoCapture(str(src))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps < 5.0 or fps > 60.0:
                fps = 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            # Resize to max 960x540 for snappy real-time CPU demo streaming
            scale = min(1.0, 960.0 / max(1, w))
            out_w = int(round(w * scale)) // 2 * 2
            out_h = int(round(h * scale)) // 2 * 2

            writer = BrowserCompatibleVideoWriter(out_video, width=out_w, height=out_h, fps=fps)
            written = 0
            max_frames = int(fps * 35)  # 35s demonstration clip
            try:
                while written < max_frames:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                        frame = cv2.resize(frame, (out_w, out_h))
                    writer.write(frame)
                    written += 1
            finally:
                writer.close()
                cap.release()
            if out_video.exists() and written >= 30:
                print(f"[Demo] Created real-footage demo video {out_video} ({written} frames from {src.name})")
                return out_video

    # Fallback: render structured synthetic surveillance clip
    w, h, fps = 960, 540, 20.0
    writer = BrowserCompatibleVideoWriter(out_video, width=w, height=h, fps=fps)
    total_frames = 300
    try:
        for i in range(total_frames):
            frame = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
            # Parking bay lines
            cv2.line(frame, (120, 320), (840, 320), (190, 190, 190), 2)
            cv2.line(frame, (260, 220), (200, 480), (190, 190, 190), 2)
            cv2.line(frame, (540, 220), (520, 480), (190, 190, 190), 2)
            # Parked car silhouette
            cv2.rectangle(frame, (270, 260), (480, 380), (65, 95, 165), -1)
            cv2.rectangle(frame, (300, 230), (440, 265), (85, 115, 180), -1)
            # Moving pedestrian approaching & loitering
            px = int(680 - min(i, 120) * 1.6)
            cv2.rectangle(frame, (px - 18, 250), (px + 18, 375), (210, 170, 120), -1)
            cv2.circle(frame, (px, 235), 14, (200, 180, 160), -1)
            cv2.putText(frame, "SYNTHETIC DEMO FALLBACK", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 220, 255), 2)
            writer.write(frame)
    finally:
        writer.close()

    print(f"[Demo] Created synthetic fallback demo video {out_video}")
    return out_video


def generate_synthetic_benchmark_frames(count: int = 30) -> Path:
    """Create a small explicitly-labeled synthetic demonstration dataset for unit tests & offline checks."""
    synth_dir = DEMO_DIR / "synthetic_frames"
    synth_dir.mkdir(parents=True, exist_ok=True)
    records = []

    rng = np.random.default_rng(42)
    w, h = 640, 360
    for idx in range(count):
        img = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        # Background parking lane gradient
        cv2.rectangle(img, (0, 140), (w, h), (58, 62, 68), -1)

        # Parked car (class 1)
        cx1, cy1, cx2, cy2 = 180, 175, 360, 285
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (70, 100, 160), -1)

        # Pedestrian (class 0): alternates between nearby and distant
        is_near = idx % 2 == 0
        if is_near:
            px1, py1, px2, py2 = 365, 170, 405, 290
            ev = "Person near parked vehicle"
        else:
            px1 = int(50 + (idx * 17) % 450)
            py1, px2, py2 = 105, px1 + 22, 168
            ev = "Walking past a vehicle"

        cv2.rectangle(img, (px1, py1), (px2, py2), (200, 160, 130), -1)
        noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        img_name = f"demo_{idx:04d}.jpg"
        img_path = synth_dir / img_name
        lbl_path = synth_dir / f"demo_{idx:04d}.txt"
        cv2.imwrite(str(img_path), img)

        lbl_lines = [
            f"1 {(cx1 + cx2) / (2 * w):.6f} {(cy1 + cy2) / (2 * h):.6f} {(cx2 - cx1) / w:.6f} {(cy2 - cy1) / h:.6f}",
            f"0 {(px1 + px2) / (2 * w):.6f} {(py1 + py2) / (2 * h):.6f} {(px2 - px1) / w:.6f} {(py2 - py1) / h:.6f}",
        ]
        lbl_path.write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")

        records.append(
            {
                "dataset_source": "SYNTHETIC_DEMO",
                "clip_id": f"demo_scene_{idx // 10}",
                "frame_idx": idx,
                "image_path": str(img_path.relative_to(ROOT_DIR).as_posix()),
                "label_path": str(lbl_path.relative_to(ROOT_DIR).as_posix()),
                "object_count": 2,
                "event_label": ev,
                "annotation_origin": "synthetic_demo",
            }
        )

    idx_path = DEMO_DIR / "synthetic_annotations_index.json"
    idx_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[Demo] Generated {count} synthetic demo frames at {synth_dir} (tagged annotation_origin='synthetic_demo')")
    return idx_path


def main() -> int:
    build_demo_video_from_real_or_synthetic()
    generate_synthetic_benchmark_frames(30)
    return 0


if __name__ == "__main__":
    sys.exit(main())
