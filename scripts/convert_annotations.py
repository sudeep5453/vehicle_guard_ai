"""Convert VIRAT Release 2.0 and MEVA KPF annotations into YOLO 6-class labels + event logs.

Custom Target Classes:
  0: person
  1: car
  2: motorcycle
  3: truck
  4: bus
  5: bicycle

Preserves original event annotations separately without mislabeling ordinary vehicle
interactions as theft or vandalism.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "datasets" / "raw"
EXTRACTED_DIR = ROOT_DIR / "datasets" / "extracted"

# VIRAT Release 2.0 object_type IDs -> custom class IDs (4=carried object ignored)
VIRAT_CLASS_MAP: dict[int, int] = {
    1: 0,  # person -> person
    2: 1,  # car -> car
    3: 3,  # other vehicles -> truck
    5: 5,  # bike / bicycle -> bicycle
}

VIRAT_EVENT_MAP: dict[int, str] = {
    1: "Vehicle interaction",
    2: "Vehicle interaction",
    3: "Vehicle interaction",
    4: "Vehicle interaction",
    5: "Vehicle interaction",
    6: "Vehicle interaction",
    7: "Normal activity",
    8: "Normal activity",
    9: "Normal activity",
    10: "Walking past a vehicle",
    11: "Normal activity",
    12: "Normal activity",
}

MEVA_TYPE_MAP: dict[str, int] = {
    "person": 0,
    "car": 1,
    "vehicle": 1,
    "sedan": 1,
    "suv": 1,
    "van": 3,
    "pickup": 3,
    "truck": 3,
    "bus": 4,
    "motorcycle": 2,
    "motorbike": 2,
    "bicycle": 5,
    "bike": 5,
}

MEVA_VEHICLE_EVENTS = {
    "person_enters_vehicle",
    "person_exits_vehicle",
    "person_opens_vehicle_door",
    "person_closes_vehicle_door",
    "person_opens_trunk",
    "person_closes_trunk",
    "person_loads_vehicle",
    "person_unloads_vehicle",
    "vehicle_starts",
    "vehicle_stops",
    "vehicle_turns_left",
    "vehicle_turns_right",
}


def _clip_yolo_box(x1: float, y1: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    x2 = x1 + w
    y2 = y1 + h
    cx1 = max(0.0, min(float(img_w), x1))
    cy1 = max(0.0, min(float(img_h), y1))
    cx2 = max(0.0, min(float(img_w), x2))
    cy2 = max(0.0, min(float(img_h), y2))
    bw = cx2 - cx1
    bh = cy2 - cy1
    if bw < 4.0 or bh < 4.0:
        return None
    return (
        (cx1 + 0.5 * bw) / img_w,
        (cy1 + 0.5 * bh) / img_h,
        bw / img_w,
        bh / img_h,
    )


def parse_virat_clip(
    clip_dir: Path,
    objects_txt: Path,
    events_txt: Path | None,
    frames_meta: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    frame_boxes: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    dim_by_frame = {f["frame_idx"]: (f["width"], f["height"]) for f in frames_meta}

    if objects_txt.exists():
        for line in objects_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            fnum = int(parts[2])
            if fnum not in dim_by_frame:
                continue
            obj_type = int(parts[7])
            custom_cls = VIRAT_CLASS_MAP.get(obj_type)
            if custom_cls is None:
                continue
            x, y, w, h = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            img_w, img_h = dim_by_frame[fnum]
            box = _clip_yolo_box(x, y, w, h, img_w, img_h)
            if box:
                frame_boxes[fnum].append((custom_cls, *box))

    frame_events: dict[int, str] = {}
    if events_txt and events_txt.exists():
        for line in events_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            etype = int(parts[1])
            fnum = int(parts[5])
            if fnum in dim_by_frame:
                mapped = VIRAT_EVENT_MAP.get(etype, "Normal activity")
                # Prioritize vehicle interaction if multiple events co-occur
                if frame_events.get(fnum) != "Vehicle interaction":
                    frame_events[fnum] = mapped

    converted: list[dict[str, Any]] = []
    for f in frames_meta:
        fnum = f["frame_idx"]
        boxes = frame_boxes.get(fnum, [])
        if not boxes:
            continue
        img_p = ROOT_DIR / f["image_path"]
        lbl_p = img_p.with_suffix(".txt")
        lines = [f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls_id, cx, cy, bw, bh in boxes]
        lbl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        converted.append(
            {
                "dataset_source": "VIRAT",
                "clip_id": clip_dir.name,
                "frame_idx": fnum,
                "image_path": f["image_path"],
                "label_path": str(lbl_p.relative_to(ROOT_DIR).as_posix()),
                "object_count": len(boxes),
                "event_label": frame_events.get(fnum, "Normal activity"),
                "annotation_origin": "dataset_original",
            }
        )
    return converted


def parse_meva_clip(
    clip_dir: Path,
    types_yml: Path | None,
    geom_yml: Path,
    activities_yml: Path | None,
    frames_meta: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dim_by_frame = {f["frame_idx"]: (f["width"], f["height"]) for f in frames_meta}
    track_class: dict[int, int] = {}

    if types_yml and types_yml.exists():
        data = yaml.load(types_yml.read_text(encoding="utf-8", errors="ignore"), Loader=YAML_LOADER) or []
        for entry in data:
            if not isinstance(entry, dict) or "types" not in entry:
                continue
            tinfo = entry["types"]
            tid = int(tinfo.get("id1", -1))
            cset = tinfo.get("cset3", {})
            for raw_lbl in cset.keys():
                mapped = MEVA_TYPE_MAP.get(str(raw_lbl).strip().lower())
                if mapped is not None:
                    track_class[tid] = mapped
                    break

    frame_events: dict[int, str] = {}
    if activities_yml and activities_yml.exists():
        act_data = yaml.load(activities_yml.read_text(encoding="utf-8", errors="ignore"), Loader=YAML_LOADER) or []
        for entry in act_data:
            if not isinstance(entry, dict) or "act" not in entry:
                continue
            act_info = entry["act"]
            act_dict = act_info.get("act3") or act_info.get("act2") or {}
            act_names = [str(k).lower() for k in act_dict.keys()]
            ev_label = (
                "Vehicle interaction"
                if any(a in MEVA_VEHICLE_EVENTS for a in act_names)
                else "Normal activity"
            )
            for ts_span in act_info.get("timespan") or []:
                tsr = ts_span.get("tsr0")
                if isinstance(tsr, list) and len(tsr) == 2:
                    s_f, e_f = int(tsr[0]), int(tsr[1])
                    for fnum in dim_by_frame:
                        if s_f <= fnum <= e_f:
                            if frame_events.get(fnum) != "Vehicle interaction":
                                frame_events[fnum] = ev_label

    frame_boxes: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    if geom_yml.exists():
        geom_data = yaml.load(geom_yml.read_text(encoding="utf-8", errors="ignore"), Loader=YAML_LOADER) or []
        for entry in geom_data:
            if not isinstance(entry, dict) or "geom" not in entry:
                continue
            g = entry["geom"]
            fnum = int(g.get("ts0", -1))
            if fnum not in dim_by_frame:
                continue
            tid = int(g.get("id1", -1))
            custom_cls = track_class.get(tid)
            if custom_cls is None:
                continue
            g0 = str(g.get("g0", "")).split()
            if len(g0) != 4:
                continue
            x1, y1, x2, y2 = float(g0[0]), float(g0[1]), float(g0[2]), float(g0[3])
            img_w, img_h = dim_by_frame[fnum]
            box = _clip_yolo_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)
            if box:
                frame_boxes[fnum].append((custom_cls, *box))

    converted: list[dict[str, Any]] = []
    for f in frames_meta:
        fnum = f["frame_idx"]
        boxes = frame_boxes.get(fnum, [])
        if not boxes:
            continue
        img_p = ROOT_DIR / f["image_path"]
        lbl_p = img_p.with_suffix(".txt")
        lines = [f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls_id, cx, cy, bw, bh in boxes]
        lbl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        converted.append(
            {
                "dataset_source": "MEVA",
                "clip_id": clip_dir.name,
                "frame_idx": fnum,
                "image_path": f["image_path"],
                "label_path": str(lbl_p.relative_to(ROOT_DIR).as_posix()),
                "object_count": len(boxes),
                "event_label": frame_events.get(fnum, "Normal activity"),
                "annotation_origin": "dataset_original",
            }
        )
    return converted


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert VIRAT & MEVA annotations to YOLO format.")
    parser.parse_args()

    index_path = EXTRACTED_DIR / "extraction_index.json"
    if not index_path.exists():
        print("[Convert] extraction_index.json not found. Run scripts/extract_frames.py first.")
        return 1

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    all_converted: list[dict[str, Any]] = []

    for clip_id, info in index_data.items():
        ds = info["dataset"]
        frames_meta = info.get("frames", [])
        if not frames_meta:
            continue

        clip_dir = EXTRACTED_DIR / ds / clip_id
        if ds == "VIRAT":
            obj_txt = RAW_DIR / "VIRAT" / f"{clip_id}.viratdata.objects.txt"
            evt_txt = RAW_DIR / "VIRAT" / f"{clip_id}.viratdata.events.txt"
            res = parse_virat_clip(clip_dir, obj_txt, evt_txt, frames_meta)
        elif ds == "MEVA":
            geom_yml = RAW_DIR / "MEVA" / f"{clip_id}.geom.yml"
            types_yml = RAW_DIR / "MEVA" / f"{clip_id}.types.yml"
            act_yml = RAW_DIR / "MEVA" / f"{clip_id}.activities.yml"
            res = parse_meva_clip(clip_dir, types_yml, geom_yml, act_yml, frames_meta)
        else:
            res = []

        print(f"[Convert:{ds}] {clip_id}: {len(res)} annotated frames converted to YOLO.")
        all_converted.extend(res)

    out_index = EXTRACTED_DIR / "converted_annotations_index.json"
    out_index.write_text(json.dumps(all_converted, indent=2), encoding="utf-8")
    print(f"[Convert] Total converted annotated frames: {len(all_converted)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
