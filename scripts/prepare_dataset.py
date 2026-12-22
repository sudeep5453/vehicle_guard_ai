"""Prepare scene-split YOLO train/val/test dataset, dataset.yaml, events log, and manifest.

Splits strictly by video/scene/camera ID (70% train, 15% val, 15% test) to prevent
temporal frame leakage between training and evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
EXTRACTED_DIR = DATASETS_DIR / "extracted"
PROCESSED_DIR = DATASETS_DIR / "processed"
MANIFESTS_DIR = DATASETS_DIR / "manifests"

CLASSES = {
    0: "person",
    1: "car",
    2: "motorcycle",
    3: "truck",
    4: "bus",
    5: "bicycle",
}


def _scene_group_key(item: dict[str, Any]) -> str:
    ds = item["dataset_source"]
    clip = item["clip_id"]
    if ds == "VIRAT":
        # Group by VIRAT camera/scene prefix (e.g., VIRAT_S_0100)
        parts = clip.split("_")
        return f"VIRAT_{parts[2][:4]}" if len(parts) >= 3 else clip
    if ds == "MEVA":
        # Group by MEVA camera ID (e.g., G329)
        cam = clip.split(".")[-1] if "." in clip else clip
        return f"MEVA_{cam}"
    return f"{ds}_{clip}"


def _clean_processed_dirs() -> None:
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = PROCESSED_DIR / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "events").mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble train/val/test YOLO dataset without leakage.")
    parser.add_argument("--target-frames", type=int, default=27000, help="Target upper cap of unique frames.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for scene assignment.")
    parser.add_argument("--include-synthetic-demo", action="store_true", help="Include synthetic_demo fallback frames if real annotations are sparse.")
    args = parser.parse_args()

    conv_idx_path = EXTRACTED_DIR / "converted_annotations_index.json"
    items: list[dict[str, Any]] = []
    if conv_idx_path.exists():
        items.extend(json.loads(conv_idx_path.read_text(encoding="utf-8")))

    synth_idx_path = DATASETS_DIR / "demo" / "synthetic_annotations_index.json"
    if (args.include_synthetic_demo or len(items) == 0) and synth_idx_path.exists():
        items.extend(json.loads(synth_idx_path.read_text(encoding="utf-8")))

    if not items:
        print("[Prepare] No annotated frames found. Run extract_frames + convert_annotations or generate_demo_data.")
        return 1

    # Respect target cap evenly across available dataset sources without duplicating anything
    if len(items) > args.target_frames:
        rng = random.Random(args.seed)
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_src[it["dataset_source"]].append(it)
        per_src_cap = max(1, args.target_frames // max(1, len(by_src)))
        sampled: list[dict[str, Any]] = []
        leftover: list[dict[str, Any]] = []
        for src_name, src_items in sorted(by_src.items()):
            if len(src_items) <= per_src_cap:
                sampled.extend(src_items)
            else:
                chosen = rng.sample(src_items, per_src_cap)
                chosen_ids = {id(x) for x in chosen}
                sampled.extend(chosen)
                leftover.extend(x for x in src_items if id(x) not in chosen_ids)
        remaining = args.target_frames - len(sampled)
        if remaining > 0 and leftover:
            sampled.extend(rng.sample(leftover, min(remaining, len(leftover))))
        items = sampled

    # Group by scene/camera to prevent leakage across train/val/test
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_scene[_scene_group_key(it)].append(it)

    scenes = sorted(by_scene.keys())
    rng = random.Random(args.seed)
    rng.shuffle(scenes)

    split_assignment: dict[str, str] = {}
    if len(scenes) >= 3:
        # Allocate scenes greedily toward 70 / 15 / 15 frame ratios while guaranteeing >=1 scene each
        total_n = sum(len(by_scene[s]) for s in scenes)
        targets = {"train": 0.70 * total_n, "val": 0.15 * total_n, "test": 0.15 * total_n}
        counts = {"train": 0, "val": 0, "test": 0}
        # Reserve 1 scene for val and 1 for test first (smallest scenes if imbalanced)
        scenes_sorted = sorted(scenes, key=lambda s: len(by_scene[s]))
        split_assignment[scenes_sorted[0]] = "test"
        counts["test"] += len(by_scene[scenes_sorted[0]])
        split_assignment[scenes_sorted[1]] = "val"
        counts["val"] += len(by_scene[scenes_sorted[1]])
        for s in scenes_sorted[2:]:
            # Pick split furthest below its target ratio
            best_sp = max(
                ("train", "val", "test"),
                key=lambda sp: (targets[sp] - counts[sp]) / max(targets[sp], 1.0),
            )
            split_assignment[s] = best_sp
            counts[best_sp] += len(by_scene[s])
    else:
        # Fallback when fewer than 3 distinct scenes exist: split by temporal thirds within each clip
        for s in scenes:
            split_assignment[s] = "MIXED_TEMPORAL"

    _clean_processed_dirs()

    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    events_records: list[dict[str, Any]] = []
    scene_split_map: dict[str, str] = {}

    for scene_key, scene_items in by_scene.items():
        assigned = split_assignment[scene_key]
        scene_items_sorted = sorted(scene_items, key=lambda x: (x["clip_id"], x.get("frame_idx", 0)))
        n_sc = len(scene_items_sorted)

        for idx, it in enumerate(scene_items_sorted):
            if assigned == "MIXED_TEMPORAL":
                ratio = idx / max(1, n_sc)
                sp = "train" if ratio < 0.70 else ("val" if ratio < 0.85 else "test")
            else:
                sp = assigned

            scene_split_map.setdefault(scene_key, assigned)

            src_img = ROOT_DIR / it["image_path"]
            src_lbl = ROOT_DIR / it["label_path"]
            if not src_img.exists() or not src_lbl.exists():
                continue

            stem = f"{it['dataset_source'].lower()}_{src_img.stem}"
            dst_img = PROCESSED_DIR / "images" / sp / f"{stem}{src_img.suffix}"
            dst_lbl = PROCESSED_DIR / "labels" / sp / f"{stem}.txt"

            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_lbl, dst_lbl)

            for line in dst_lbl.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    class_counts[CLASSES.get(cid, str(cid))] += 1

            split_counts[sp] += 1
            source_counts[it["dataset_source"]] += 1
            origin_counts[it.get("annotation_origin", "unknown")] += 1
            event_counts[it.get("event_label", "Unknown activity")] += 1

            events_records.append(
                {
                    "sample_uid": f"{sp}/{stem}",
                    "dataset_source": it["dataset_source"],
                    "scene_group": scene_key,
                    "clip_id": it["clip_id"],
                    "frame_idx": it.get("frame_idx", 0),
                    "split": sp,
                    "event_label": it.get("event_label", "Unknown activity"),
                    "annotation_origin": it.get("annotation_origin", "unknown"),
                }
            )

    # Save events index
    events_out = PROCESSED_DIR / "events" / "events_index.json"
    events_out.write_text(json.dumps({"events": events_records}, indent=2), encoding="utf-8")

    # Save dataset.yaml
    dataset_yaml = {
        "path": str(PROCESSED_DIR.resolve().as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    yaml_path = DATASETS_DIR / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    # Save manifest
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    sources_meta = {}
    sm_path = MANIFESTS_DIR / "sources_manifest.json"
    if sm_path.exists():
        sources_meta = json.loads(sm_path.read_text(encoding="utf-8")).get("official_sources", {})

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "total_frames": sum(split_counts.values()),
        "splits": dict(split_counts),
        "sources": dict(source_counts),
        "origin_counts": dict(origin_counts),
        "class_instances": dict(class_counts),
        "event_counts": dict(event_counts),
        "scene_splits": scene_split_map,
        "official_sources": sources_meta,
    }
    manifest_path = MANIFESTS_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[Prepare] Total frames: {manifest['total_frames']} | Splits: {manifest['splits']}")
    print(f"[Prepare] Sources: {manifest['sources']} | Origins: {manifest['origin_counts']}")
    print(f"[Prepare] Wrote {yaml_path} and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
