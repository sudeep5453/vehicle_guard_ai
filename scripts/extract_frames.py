"""Extract deduplicated, integrity-verified frames from raw VIRAT and MEVA surveillance videos.

When annotation files exist alongside videos, optionally restrict extraction to frames
that actually have human object annotations (using fast cap.grab() skipping) so we avoid
wasting disk/CPU on unannotated segments and never duplicate frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "datasets" / "raw"
EXTRACTED_DIR = ROOT_DIR / "datasets" / "extracted"
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_annotated_frame_indices(ds_name: str, clip_id: str) -> set[int] | None:
    if ds_name == "VIRAT":
        obj_txt = RAW_DIR / "VIRAT" / f"{clip_id}.viratdata.objects.txt"
        if not obj_txt.exists():
            return None
        frames: set[int] = set()
        for line in obj_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 8 and int(parts[7]) in (1, 2, 3, 5):
                frames.add(int(parts[2]))
        return frames

    if ds_name == "MEVA":
        geom_yml = RAW_DIR / "MEVA" / f"{clip_id}.geom.yml"
        types_yml = RAW_DIR / "MEVA" / f"{clip_id}.types.yml"
        if not geom_yml.exists():
            return None

        valid_ids: set[int] | None = None
        if types_yml.exists():
            tdata = yaml.load(types_yml.read_text(encoding="utf-8", errors="ignore"), Loader=YAML_LOADER) or []
            valid_ids = set()
            for entry in tdata:
                if isinstance(entry, dict) and "types" in entry:
                    cset = entry["types"].get("cset3", {})
                    if any(
                        str(k).strip().lower()
                        in {"person", "car", "vehicle", "sedan", "suv", "van", "pickup", "truck", "bus", "motorcycle", "motorbike", "bicycle", "bike"}
                        for k in cset.keys()
                    ):
                        valid_ids.add(int(entry["types"].get("id1", -1)))

        gdata = yaml.load(geom_yml.read_text(encoding="utf-8", errors="ignore"), Loader=YAML_LOADER) or []
        frames = set()
        for entry in gdata:
            if isinstance(entry, dict) and "geom" in entry:
                g = entry["geom"]
                if valid_ids is None or int(g.get("id1", -1)) in valid_ids:
                    frames.add(int(g.get("ts0", -1)))
        return frames

    return None


def extract_clip_frames(
    video_path: Path,
    out_dir: Path,
    prefix: str,
    target_frames_set: set[int] | None = None,
    stride: int = 1,
    max_frames: int = 10000,
) -> tuple[list[dict], int, int]:
    """Extract unique, non-corrupt frames from a video clip.

    Returns (extracted_records, skipped_corrupt, skipped_duplicate).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[Extract] WARNING: Failed to open {video_path}")
        return [], 1, 0

    records: list[dict] = []
    seen_md5: set[str] = set()
    prev_small_gray: np.ndarray | None = None
    skipped_corrupt = 0
    skipped_dup = 0
    frame_idx = 0
    max_target = max(target_frames_set) if target_frames_set else None

    try:
        while len(records) < max_frames:
            if max_target is not None and frame_idx > max_target:
                break

            should_keep = (frame_idx % max(1, stride) == 0)
            if target_frames_set is not None:
                should_keep = should_keep and (frame_idx in target_frames_set)

            if not should_keep:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame.size == 0 or frame.shape[0] < 32 or frame.shape[1] < 32:
                skipped_corrupt += 1
                frame_idx += 1
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if float(np.std(gray)) < 2.0:
                skipped_corrupt += 1
                frame_idx += 1
                continue

            small_gray = cv2.resize(gray, (160, 90))
            if prev_small_gray is not None:
                mad = float(np.mean(cv2.absdiff(small_gray, prev_small_gray)))
                if mad < 0.15:
                    skipped_dup += 1
                    frame_idx += 1
                    continue

            img_name = f"{prefix}_f{frame_idx:06d}.jpg"
            img_path = out_dir / img_name
            ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok_enc:
                skipped_corrupt += 1
                frame_idx += 1
                continue

            raw_bytes = buf.tobytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()
            if md5 in seen_md5:
                skipped_dup += 1
                frame_idx += 1
                continue

            prev_small_gray = small_gray
            seen_md5.add(md5)
            img_path.write_bytes(raw_bytes)

            try:
                rel_img_path = img_path.relative_to(ROOT_DIR).as_posix()
            except ValueError:
                rel_img_path = img_path.as_posix()

            records.append(
                {
                    "frame_idx": frame_idx,
                    "image_path": rel_img_path,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
            )
            frame_idx += 1
    finally:
        cap.release()

    return records, skipped_corrupt, skipped_dup


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract frames from VIRAT and MEVA videos.")
    parser.add_argument("--stride", type=int, default=1, help="Extract every N-th annotated frame.")
    parser.add_argument("--max-per-video", type=int, default=6000, help="Max frames per video.")
    parser.add_argument(
        "--include-unannotated",
        action="store_true",
        help="Also extract frames without annotation records.",
    )
    args = parser.parse_args()

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for ds_name in ("VIRAT", "MEVA"):
        ds_raw = RAW_DIR / ds_name
        if not ds_raw.exists():
            continue
        videos = sorted(list(ds_raw.glob("*.mp4")) + list(ds_raw.glob("*.avi")))
        for vid in videos:
            clip_id = vid.stem
            target_set = None if args.include_unannotated else load_annotated_frame_indices(ds_name, clip_id)
            out_dir = EXTRACTED_DIR / ds_name / clip_id
            recs, corrupt, dup = extract_clip_frames(
                vid,
                out_dir=out_dir,
                prefix=f"{ds_name.lower()}_{clip_id}",
                target_frames_set=target_set,
                stride=args.stride,
                max_frames=args.max_per_video,
            )
            summary[clip_id] = {
                "dataset": ds_name,
                "video": str(vid.relative_to(ROOT_DIR).as_posix()),
                "extracted_frames": len(recs),
                "skipped_corrupt": corrupt,
                "skipped_duplicates": dup,
                "frames": recs,
            }
            print(
                f"[Extract:{ds_name}] {clip_id}: {len(recs)} unique frames (dup={dup}, corrupt={corrupt})",
                flush=True,
            )

    index_path = EXTRACTED_DIR / "extraction_index.json"
    index_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Extract] Wrote extraction index to {index_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
