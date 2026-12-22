"""Independent evaluation script comparing Fixed 2D, Adaptive Perspective, and 3D Depth Verification.

Evaluates on held-out test images and preserves separate object detection metrics (mAP) vs
spatial proximity event metrics. Never fabricates or adjusts results to match reference values.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / "configs" / ".matplotlib"))
sys.path.insert(0, str(ROOT_DIR))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from computer_vision.adaptive_perspective import AdaptivePerspectiveAnalyzer
from computer_vision.depth_estimation import MonocularDepthEstimator
from computer_vision.depth_verification import DepthVerificationAnalyzer
from computer_vision.detector import YOLO11Detector, get_hardware_info
from computer_vision.fixed_distance import FixedDistanceAnalyzer
from computer_vision.geometry import compute_iou
from computer_vision.types import CUSTOM_CLASS_NAMES, PERSON_CLASS_ID, VEHICLE_CLASS_IDS, TrackedObject


def _load_test_samples(max_samples: int) -> tuple[list[dict[str, Any]], list[str]]:
    test_img_dir = ROOT_DIR / "datasets" / "processed" / "images" / "test"
    test_lbl_dir = ROOT_DIR / "datasets" / "processed" / "labels" / "test"
    events_path = ROOT_DIR / "datasets" / "processed" / "events" / "events_index.json"

    limitations: list[str] = []
    event_map: dict[str, dict[str, Any]] = {}
    if events_path.exists():
        raw = json.loads(events_path.read_text(encoding="utf-8"))
        for ev in raw.get("events", []):
            event_map[ev["sample_uid"]] = ev

    imgs = sorted(test_img_dir.glob("*.*")) if test_img_dir.exists() else []
    if not imgs:
        limitations.append("No held-out test images found in datasets/processed/images/test/.")
        return [], limitations

    # Stratify evenly across positive (Vehicle interaction) and negative (Normal) event frames
    pos_imgs: list[Path] = []
    neg_imgs: list[Path] = []
    other_imgs: list[Path] = []
    for img_p in imgs:
        ev = event_map.get(f"test/{img_p.stem}", {})
        ev_label = ev.get("event_label", "Unknown activity")
        if ev_label in (
            "Vehicle interaction",
            "Person near parked vehicle",
            "Prolonged loitering",
            "Suspected theft attempt",
            "Suspected vandalism",
        ):
            pos_imgs.append(img_p)
        elif ev_label in ("Normal activity", "Walking past a vehicle"):
            neg_imgs.append(img_p)
        else:
            other_imgs.append(img_p)

    def _evenly_spaced(lst: list[Path], cap: int) -> list[Path]:
        if len(lst) <= cap:
            return lst
        step = len(lst) / max(1, cap)
        return [lst[int(i * step)] for i in range(cap)]

    half = max(1, max_samples // 2)
    selected_pos = _evenly_spaced(pos_imgs, half)
    selected_neg = _evenly_spaced(neg_imgs, max_samples - len(selected_pos))
    imgs = selected_pos + selected_neg
    if len(imgs) < max_samples and other_imgs:
        imgs.extend(_evenly_spaced(other_imgs, max_samples - len(imgs)))

    samples: list[dict[str, Any]] = []
    has_positive_events = False
    for img_p in imgs:
        sample_uid = f"test/{img_p.stem}"
        ev = event_map.get(sample_uid, {})
        ev_label = ev.get("event_label", "Unknown activity")
        origin = ev.get("annotation_origin", "unknown")

        # Determine frame-level ground-truth proximity label from original dataset event annotation
        if ev_label in (
            "Vehicle interaction",
            "Person near parked vehicle",
            "Prolonged loitering",
            "Suspected theft attempt",
            "Suspected vandalism",
        ):
            gt_proximate = 1
            has_positive_events = True
        elif ev_label in ("Normal activity", "Walking past a vehicle"):
            gt_proximate = 0
        else:
            gt_proximate = None

        lbl_p = test_lbl_dir / f"{img_p.stem}.txt"
        samples.append(
            {
                "sample_uid": sample_uid,
                "image_path": img_p,
                "label_path": lbl_p if lbl_p.exists() else None,
                "event_label": ev_label,
                "annotation_origin": origin,
                "gt_proximate": gt_proximate,
            }
        )

    if not has_positive_events:
        limitations.append(
            "Held-out test split lacks positive human-annotated Vehicle interaction events; "
            "recall and TP counts reflect available positive annotations only."
        )

    return samples, limitations


def _evaluate_object_detection(
    samples: list[dict[str, Any]],
    cached_detections: dict[str, list[Any]],
) -> dict[str, Any]:
    """Compute per-class AP@50 and overall mAP@50 against held-out YOLO ground-truth labels."""
    preds_by_cls: dict[int, list[tuple[str, float, tuple[float, float, float, float]]]] = {
        c: [] for c in CUSTOM_CLASS_NAMES
    }
    gts_by_cls_img: dict[tuple[int, str], list[tuple[float, float, float, float]]] = {}
    gt_counts: dict[int, int] = {c: 0 for c in CUSTOM_CLASS_NAMES}

    for s in samples:
        lbl_p = s.get("label_path")
        img_p = s.get("image_path")
        uid = s["sample_uid"]
        if not lbl_p or not Path(lbl_p).exists() or not img_p:
            continue
        frame = cv2.imread(str(img_p))
        if frame is None:
            continue
        ih, iw = frame.shape[:2]

        for line in Path(lbl_p).read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            if cid not in CUSTOM_CLASS_NAMES:
                continue
            cx, cy, bw, bh = (float(x) for x in parts[1:])
            box = (
                (cx - 0.5 * bw) * iw,
                (cy - 0.5 * bh) * ih,
                (cx + 0.5 * bw) * iw,
                (cy + 0.5 * bh) * ih,
            )
            gts_by_cls_img.setdefault((cid, uid), []).append(box)
            gt_counts[cid] += 1

        for d in cached_detections.get(uid, []):
            preds_by_cls.setdefault(d.class_id, []).append((uid, d.confidence, d.bbox))

    ap_per_class: dict[str, float] = {}
    total_tp, total_fp, total_gt = 0, 0, 0

    for cid, cname in CUSTOM_CLASS_NAMES.items():
        n_gt = gt_counts[cid]
        if n_gt == 0:
            continue
        total_gt += n_gt
        plist = sorted(preds_by_cls[cid], key=lambda x: x[1], reverse=True)
        matched_flags: dict[str, list[bool]] = {
            uid: [False] * len(boxes)
            for (c, uid), boxes in gts_by_cls_img.items()
            if c == cid
        }
        tp_arr = np.zeros(len(plist), dtype=np.float32)
        fp_arr = np.zeros(len(plist), dtype=np.float32)

        for i, (uid, _, pbox) in enumerate(plist):
            gt_boxes = gts_by_cls_img.get((cid, uid), [])
            best_iou, best_j = 0.0, -1
            for j, gbox in enumerate(gt_boxes):
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.50 and best_j >= 0 and not matched_flags[uid][best_j]:
                matched_flags[uid][best_j] = True
                tp_arr[i] = 1.0
            else:
                fp_arr[i] = 1.0

        total_tp += int(tp_arr.sum())
        total_fp += int(fp_arr.sum())
        tp_cum = np.cumsum(tp_arr)
        fp_cum = np.cumsum(fp_arr)
        recalls = tp_cum / max(n_gt, 1)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
        # 11-point / area-under-envelope AP@50
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for k in range(len(mpre) - 1, 0, -1):
            mpre[k - 1] = max(mpre[k - 1], mpre[k])
        idx_chg = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx_chg + 1] - mrec[idx_chg]) * mpre[idx_chg + 1]))
        ap_per_class[cname] = round(ap, 4)

    map50 = round(sum(ap_per_class.values()) / max(1, len(ap_per_class)), 4)
    det_prec = round(total_tp / max(1, total_tp + total_fp), 4)
    det_rec = round(total_tp / max(1, total_gt), 4)
    return {
        "available": True,
        "evaluated_images": len(samples),
        "total_gt_boxes": total_gt,
        "map50": map50,
        "precision": det_prec,
        "recall": det_rec,
        "ap50_per_class": ap_per_class,
        "note": "Exact IoU>=0.50 AP computed on held-out test split with unified 6-class mapping.",
    }


def _compute_metrics(
    name: str,
    label: str,
    y_true: list[int],
    y_pred: list[int],
    scores: list[float],
    latencies_ms: list[float],
    assumed_fps_for_rate: float = 5.0,
) -> dict[str, Any]:
    if not y_true:
        return {
            "method": name,
            "label": label,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "accuracy": 0.0,
            "avg_latency_ms": 0.0,
            "avg_fps": 0.0,
            "false_alarms_per_hour": 0.0,
        }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    avg_lat = float(sum(latencies_ms) / max(1, len(latencies_ms)))
    avg_fps = 1000.0 / avg_lat if avg_lat > 1e-3 else 0.0
    # Equivalent hours of sampled frames at nominal sampled rate
    sampled_hours = max(1e-4, (len(y_true) / assumed_fps_for_rate) / 3600.0)
    fa_per_hour = fp / sampled_hours

    return {
        "method": name,
        "label": label,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(acc, 4),
        "avg_latency_ms": round(avg_lat, 2),
        "avg_fps": round(avg_fps, 2),
        "false_alarms_per_hour": round(fa_per_hour, 2),
        "_y_true": y_true,
        "_y_pred": y_pred,
        "_scores": scores,
    }


def _generate_charts(strategies: dict[str, dict[str, Any]], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    keys = ["fixed_2d", "adaptive_perspective", "depth_verification"]
    labels = [strategies[k]["label"] for k in keys]

    # 1. Precision / Recall / F1 Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=130)
    fig.patch.set_facecolor("#091225")
    ax.set_facecolor("#050a14")
    x = np.arange(len(keys))
    w = 0.25
    ax.bar(x - w, [strategies[k]["precision"] for k in keys], width=w, label="Precision", color="#06b6d4")
    ax.bar(x, [strategies[k]["recall"] for k in keys], width=w, label="Recall", color="#10b981")
    ax.bar(x + w, [strategies[k]["f1_score"] for k in keys], width=w, label="F1-Score", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#e2e8f0")
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors="#94a3b8")
    ax.legend()
    ax.set_title("Spatial Strategy Quality Comparison (Measured)", color="#f8fafc")
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.6)
    fig.tight_layout()
    plt.savefig(charts_dir / "precision_recall_f1.png")
    plt.close(fig)

    # 2. FPS Comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    fig.patch.set_facecolor("#091225")
    ax.set_facecolor("#050a14")
    ax.bar(labels, [strategies[k]["avg_fps"] for k in keys], color=["#38bdf8", "#22d3ee", "#818cf8"])
    ax.tick_params(colors="#94a3b8")
    ax.set_ylabel("Frames Per Second (FPS)", color="#cbd5e1")
    ax.set_title("Measured End-to-End Inference Throughput (FPS)", color="#f8fafc")
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.6)
    fig.tight_layout()
    plt.savefig(charts_dir / "fps_comparison.png")
    plt.close(fig)

    # 3. False Alarm Comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    fig.patch.set_facecolor("#091225")
    ax.set_facecolor("#050a14")
    ax.bar(labels, [strategies[k]["fp"] for k in keys], color=["#ef4444", "#f97316", "#10b981"])
    ax.tick_params(colors="#94a3b8")
    ax.set_ylabel("False Positive Count on Test Set", color="#cbd5e1")
    ax.set_title("False Proximity Alarms by Strategy", color="#f8fafc")
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.6)
    fig.tight_layout()
    plt.savefig(charts_dir / "false_alarm_comparison.png")
    plt.close(fig)

    # 4. Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=130)
    fig.patch.set_facecolor("#091225")
    for ax, k in zip(axes, keys):
        m = strategies[k]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(mat, cmap="Blues")
        ax.set_title(m["label"], color="#f8fafc", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Neg", "Pred Pos"], color="#cbd5e1", fontsize=8)
        ax.set_yticklabels(["True Neg", "True Pos"], color="#cbd5e1", fontsize=8)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(mat[r, c]), ha="center", va="center", color="#0f172a" if mat[r, c] > mat.max() * 0.5 else "#f8fafc", fontweight="bold")
    fig.tight_layout()
    plt.savefig(charts_dir / "confusion_matrices.png")
    plt.close(fig)

    # 5. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=130)
    fig.patch.set_facecolor("#091225")
    ax.set_facecolor("#050a14")
    for k, col in zip(keys, ["#38bdf8", "#10b981", "#f59e0b"]):
        yt = strategies[k].get("_y_true", [])
        sc = strategies[k].get("_scores", [])
        if yt and any(yt):
            p_arr, r_arr, _ = precision_recall_curve(yt, sc)
            ax.plot(r_arr, p_arr, label=strategies[k]["label"], color=col, linewidth=2)
    ax.set_xlabel("Recall", color="#cbd5e1")
    ax.set_ylabel("Precision", color="#cbd5e1")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors="#94a3b8")
    ax.legend()
    ax.set_title("Precision-Recall Curves", color="#f8fafc")
    ax.grid(color="#1e293b", linestyle="--", alpha=0.6)
    fig.tight_layout()
    plt.savefig(charts_dir / "precision_recall_curves.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate spatial strategies on held-out test set.")
    parser.add_argument("--max-samples", type=int, default=120)
    parser.add_argument("--model", default="models/yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--skip-depth", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples, limitations = _load_test_samples(args.max_samples)
    eval_samples = [s for s in samples if s["gt_proximate"] is not None]
    if not eval_samples:
        limitations.append("No test frames had unambiguous event ground truth (gt_proximate in {0, 1}).")
    limitations.append(
        "Single-frame spatial evaluation excludes temporal duration gating (3s-20s loitering filter), "
        "so brief walking-past-car moments count as single-frame proximity."
    )

    model_p = (ROOT_DIR / args.model).resolve() if not Path(args.model).is_absolute() else Path(args.model)
    detector = YOLO11Detector(
        model_path=str(model_p),
        custom_model_path=None,
        use_custom_if_available=False,
        device="auto",
        confidence_threshold=args.conf,
        imgsz=args.imgsz,
    )
    fixed_analyzer = FixedDistanceAnalyzer(distance_threshold_px=120.0)
    adaptive_analyzer = AdaptivePerspectiveAnalyzer(adaptive_distance_ratio=0.95)
    depth_estimator = MonocularDepthEstimator(
        local_model_dir=str(ROOT_DIR / "models" / "dpt-large"),
        device=detector.device,
        inference_interval=1,
    )
    depth_analyzer = DepthVerificationAnalyzer(
        adaptive_analyzer=adaptive_analyzer,
        depth_estimator=depth_estimator,
        depth_diff_threshold=0.18,
    )

    cached_detections: dict[str, list[Any]] = {}
    y_true: list[int] = []
    preds = {"fixed_2d": [], "adaptive_perspective": [], "depth_verification": []}
    scores = {"fixed_2d": [], "adaptive_perspective": [], "depth_verification": []}
    lats = {"fixed_2d": [], "adaptive_perspective": [], "depth_verification": []}

    for idx, sample in enumerate(eval_samples):
        frame = cv2.imread(str(sample["image_path"]))
        if frame is None:
            continue
        h = frame.shape[0]

        t0 = time.perf_counter()
        dets = detector.detect(frame)
        det_ms = (time.perf_counter() - t0) * 1000.0
        cached_detections[sample["sample_uid"]] = dets

        tracks = [
            TrackedObject(
                track_id=i + 1,
                class_id=d.class_id,
                class_name=d.class_name,
                bbox=d.bbox,
                confidence=d.confidence,
                is_parked=d.is_vehicle,
            )
            for i, d in enumerate(dets)
        ]
        persons = [t for t in tracks if t.is_person]
        vehicles = [t for t in tracks if t.is_vehicle]

        y_true.append(int(sample["gt_proximate"]))

        # Method A
        tf0 = time.perf_counter()
        res_f = fixed_analyzer.evaluate_frame(persons, vehicles)
        tf_ms = det_ms + (time.perf_counter() - tf0) * 1000.0
        preds["fixed_2d"].append(1 if any(r.is_proximate for r in res_f) else 0)
        scores["fixed_2d"].append(
            max([1.0 / (1.0 + r.normalized_distance) for r in res_f], default=0.0)
        )
        lats["fixed_2d"].append(tf_ms)

        # Method B
        ta0 = time.perf_counter()
        res_a = adaptive_analyzer.evaluate_frame(persons, vehicles, frame_height=h)
        ta_ms = det_ms + (time.perf_counter() - ta0) * 1000.0
        preds["adaptive_perspective"].append(1 if any(r.is_proximate for r in res_a) else 0)
        scores["adaptive_perspective"].append(
            max(
                [0.0 if r.rejected_by_perspective else 1.0 / (1.0 + r.normalized_distance) for r in res_a],
                default=0.0,
            )
        )
        lats["adaptive_perspective"].append(ta_ms)

        # Method C
        td0 = time.perf_counter()
        if not args.skip_depth and persons and vehicles:
            depth_map, _, _, _ = depth_estimator.estimate_depth_map(frame, frame_index=idx, force=True)
        else:
            depth_map = None
        res_d = depth_analyzer.evaluate_frame(persons, vehicles, depth_map=depth_map, frame_height=h)
        td_ms = det_ms + (time.perf_counter() - td0) * 1000.0
        preds["depth_verification"].append(1 if any(r.is_proximate for r in res_d) else 0)
        scores["depth_verification"].append(
            max(
                [0.0 if (r.rejected_by_depth or r.rejected_by_perspective) else 1.0 / (1.0 + r.normalized_distance) for r in res_d],
                default=0.0,
            )
        )
        lats["depth_verification"].append(td_ms)

    obj_det_metrics = _evaluate_object_detection(eval_samples, cached_detections)

    m_fixed = _compute_metrics("fixed_2d", "Fixed 2D Euclidean", y_true, preds["fixed_2d"], scores["fixed_2d"], lats["fixed_2d"])
    m_adapt = _compute_metrics("adaptive_perspective", "Adaptive Perspective", y_true, preds["adaptive_perspective"], scores["adaptive_perspective"], lats["adaptive_perspective"])
    m_depth = _compute_metrics("depth_verification", "3D Depth Verification", y_true, preds["depth_verification"], scores["depth_verification"], lats["depth_verification"])

    base_fp = m_fixed["fp"]
    if base_fp > 0:
        m_adapt["false_alarm_reduction_pct"] = round(((base_fp - m_adapt["fp"]) / base_fp) * 100.0, 2)
        m_depth["false_alarm_reduction_pct"] = round(((base_fp - m_depth["fp"]) / base_fp) * 100.0, 2)
    else:
        m_adapt["false_alarm_reduction_pct"] = 0.0
        m_depth["false_alarm_reduction_pct"] = 0.0

    strategies_raw = {
        "fixed_2d": m_fixed,
        "adaptive_perspective": m_adapt,
        "depth_verification": m_depth,
    }

    charts_dir = ROOT_DIR / "results" / "charts"
    _generate_charts(strategies_raw, charts_dir)

    # Strip private arrays before JSON serialization
    strategies_clean = {
        k: {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
        for k, v in strategies_raw.items()
    }

    hw = get_hardware_info()
    vm = psutil.virtual_memory()
    report_json = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "evaluated_samples": len(y_true),
            "seed": args.seed,
            "yolo_model": detector.model_path.name,
            "dpt_model": "Intel/dpt-large" if not args.skip_depth else "skipped",
            "device": detector.device,
            "device_name": hw["device_name"],
            "os": platform.platform(),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "thresholds": {
                "confidence": detector.confidence_threshold,
                "fixed_distance_px": fixed_analyzer.distance_threshold_px,
                "adaptive_distance_ratio": adaptive_analyzer.adaptive_distance_ratio,
                "depth_diff_threshold": depth_analyzer.depth_diff_threshold,
            },
        },
        "object_detection": obj_det_metrics,
        "spatial_strategies": strategies_clean,
        "limitations": limitations,
    }

    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    with open(results_dir / "evaluation.csv", "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["method", "tp", "fp", "tn", "fn", "precision", "recall", "f1_score", "accuracy", "avg_fps", "avg_latency_ms", "false_alarm_reduction_pct"])
        for k in ("fixed_2d", "adaptive_perspective", "depth_verification"):
            m = strategies_clean[k]
            writer.writerow([
                m["label"], m["tp"], m["fp"], m["tn"], m["fn"],
                m["precision"], m["recall"], m["f1_score"], m["accuracy"],
                m["avg_fps"], m["avg_latency_ms"], m.get("false_alarm_reduction_pct", 0.0),
            ])

    md_lines = [
        "# Experimental Evaluation Report — VEHICLE GUARD AI",
        "",
        f"- **Generated At:** {report_json['metadata']['generated_at']}",
        f"- **Hardware:** {hw['device_name']} ({platform.platform()}, {report_json['metadata']['ram_total_gb']} GB RAM)",
        f"- **Detector:** `{detector.model_path.name}` (conf={detector.confidence_threshold})",
        f"- **Evaluated Held-Out Test Frames:** {len(y_true)}",
        "",
        "## Object Detection Evaluation (Held-Out Test Split)",
        f"- Status: {obj_det_metrics.get('note', '')}",
        f"- mAP@50: `{obj_det_metrics.get('map50', 'N/A')}` | mAP@50-95: `{obj_det_metrics.get('map50_95', 'N/A')}`",
        "",
        "## Spatial Proximity Strategies (Measured Independently)",
        "| Strategy | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | Avg FPS | FA Reduction |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in ("fixed_2d", "adaptive_perspective", "depth_verification"):
        m = strategies_clean[k]
        md_lines.append(
            f"| {m['label']} | {m['tp']} | {m['fp']} | {m['tn']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | {m['accuracy']:.4f} | "
            f"{m['avg_fps']:.2f} | {m.get('false_alarm_reduction_pct', 0.0):.1f}% |"
        )
    if limitations:
        md_lines.extend(["", "## Reported Limitations", *[f"- {lim}" for lim in limitations]])
    (results_dir / "experiment_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    detector.release()
    depth_estimator.release()
    print(json.dumps(report_json, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
