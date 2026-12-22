"""Validate prepared YOLO dataset integrity, bounding boxes, and split non-leakage."""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
MANIFEST_PATH = ROOT_DIR / "datasets" / "manifests" / "dataset_manifest.json"
DATASET_YAML_PATH = ROOT_DIR / "datasets" / "dataset.yaml"


def _validate_single_item(args: tuple[str, Path, Path, bool]) -> tuple[str, str, str | None, str | None]:
    split, img_p, lbl_dir, full_decode = args
    data = img_p.read_bytes()
    if len(data) < 128 or data[:2] != b"\xff\xd8":
        return split, img_p.name, "", f"Corrupt or non-JPEG image header: {img_p}"

    if full_decode:
        decoded = cv2.imread(str(img_p))
        if decoded is None or decoded.size == 0:
            return split, img_p.name, "", f"Corrupt image decode: {img_p}"

    md5 = hashlib.md5(data).hexdigest()
    lbl_p = lbl_dir / f"{img_p.stem}.txt"
    if not lbl_p.exists():
        return split, img_p.name, md5, f"Missing label file for {img_p.name}"

    lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return split, img_p.name, md5, f"Empty label file: {lbl_p.name}"

    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            return split, img_p.name, md5, f"Malformed YOLO line in {lbl_p.name}"
        cid = int(parts[0])
        cx, cy, bw, bh = (float(x) for x in parts[1:])
        if cid not in range(6) or not (
            0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0
        ):
            return split, img_p.name, md5, f"Invalid YOLO label bounds in {lbl_p.name}"

    return split, img_p.name, md5, None


def validate(full_decode_limit_per_split: int = 200) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    seen_hashes: dict[str, str] = {}
    stats = {"splits": {}, "duplicate_hashes": 0, "corrupt_images": 0, "invalid_labels": 0}

    if not DATASET_YAML_PATH.exists():
        errors.append("Missing datasets/dataset.yaml")

    tasks: list[tuple[str, Path, Path, bool]] = []
    for split in ("train", "val", "test"):
        img_dir = PROCESSED_DIR / "images" / split
        lbl_dir = PROCESSED_DIR / "labels" / split
        imgs = sorted(img_dir.glob("*.*")) if img_dir.exists() else []
        stats["splits"][split] = 0
        stride = max(1, len(imgs) // max(1, full_decode_limit_per_split))
        for idx, img_p in enumerate(imgs):
            tasks.append((split, img_p, lbl_dir, (idx % stride == 0)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, img_name, md5, err in pool.map(_validate_single_item, tasks):
            if err:
                if "image" in err.lower() or "jpeg" in err.lower():
                    stats["corrupt_images"] += 1
                else:
                    stats["invalid_labels"] += 1
                errors.append(err)
                continue

            if md5 in seen_hashes:
                stats["duplicate_hashes"] += 1
                warnings.append(f"Duplicate image hash: {img_name} matches {seen_hashes[md5]}")
            else:
                seen_hashes[md5] = f"{split}/{img_name}"

            stats["splits"][split] += 1

    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        scene_splits = manifest.get("scene_splits", {})
        if any(v == "MIXED_TEMPORAL" for v in scene_splits.values()):
            warnings.append("Fewer than 3 scenes available; temporal split fallback used.")

    report = {
        "valid": len(errors) == 0,
        "stats": stats,
        "errors": errors[:25],
        "warnings": warnings[:25],
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    rep = validate()
    return 0 if rep["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
