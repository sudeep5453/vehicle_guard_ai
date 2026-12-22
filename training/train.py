"""YOLO11 custom transfer-learning training script for Vehicle Guard AI.

Supports automatic hardware batch selection, early stopping, checkpoint saving to
models/best.pt, live JSON progress reporting, and training loss chart export.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent.parent / "configs" / ".ultralytics"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from computer_vision.detector import resolve_device


def auto_select_batch_size(device: str, imgsz: int) -> int:
    if device == "cuda" and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 12.0 and imgsz <= 640:
            return 16
        if vram_gb >= 6.0 and imgsz <= 640:
            return 8
        return 4
    avail_ram_gb = psutil.virtual_memory().available / (1024**3)
    if avail_ram_gb >= 8.0 and imgsz <= 640:
        return 8
    return 4


def _save_loss_chart(history: list[dict[str, Any]], out_path: Path) -> None:
    if not history:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    map50 = [h["map50"] for h in history]

    fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=130)
    fig.patch.set_facecolor("#091225")
    ax1.set_facecolor("#050a14")
    ax1.plot(epochs, train_loss, color="#f97316", marker="o", label="Train Box+Cls Loss")
    ax1.set_xlabel("Epoch", color="#cbd5e1")
    ax1.set_ylabel("Training Loss", color="#f97316")
    ax1.tick_params(colors="#94a3b8")
    ax1.grid(color="#1e293b", linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(epochs, map50, color="#22d3ee", marker="s", label="Val mAP@50")
    ax2.set_ylabel("Validation mAP@50", color="#22d3ee")
    ax2.tick_params(colors="#94a3b8")

    plt.title("YOLO11 Custom Surveillance Training Curve", color="#f8fafc")
    fig.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO11 on custom 6-class dataset.")
    parser.add_argument("--model", default="models/yolo11n.pt", help="Base YOLO11 checkpoint path.")
    parser.add_argument("--data", default="datasets/dataset.yaml", help="Path to dataset.yaml.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", default="auto")
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction to train on (0.01-1.0).")
    parser.add_argument("--subset-yaml", action="store_true", help="Create a compact stratified subset YAML for fast CPU verification.")
    parser.add_argument("--subset-train-n", type=int, default=280)
    parser.add_argument("--subset-val-n", type=int, default=70)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-file", default=None)
    args = parser.parse_args()

    from ultralytics import YOLO
    import random
    import yaml

    device = resolve_device(args.device)
    batch_size = (
        auto_select_batch_size(device, args.imgsz)
        if str(args.batch).lower() == "auto"
        else int(args.batch)
    )

    data_path = (ROOT_DIR / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"dataset.yaml not found at {data_path}")

    if args.subset_yaml:
        base_cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
        proc_root = Path(base_cfg["path"])
        sub_dir = ROOT_DIR / "datasets" / "cpu_subset"
        rng = random.Random(args.seed)
        for sp, limit in (("train", args.subset_train_n), ("val", args.subset_val_n)):
            img_src_dir = proc_root / "images" / sp
            lbl_src_dir = proc_root / "labels" / sp
            img_dst_dir = sub_dir / "images" / sp
            lbl_dst_dir = sub_dir / "labels" / sp
            img_dst_dir.mkdir(parents=True, exist_ok=True)
            lbl_dst_dir.mkdir(parents=True, exist_ok=True)
            # Clear stale links/files
            for f in list(img_dst_dir.glob("*")) + list(lbl_dst_dir.glob("*")):
                f.unlink()
            all_imgs = sorted(img_src_dir.glob("*.jpg"))
            chosen = rng.sample(all_imgs, min(limit, len(all_imgs)))
            for im in chosen:
                shutil.copy2(im, img_dst_dir / im.name)
                lbl = lbl_src_dir / f"{im.stem}.txt"
                if lbl.exists():
                    shutil.copy2(lbl, lbl_dst_dir / lbl.name)
        sub_yaml = ROOT_DIR / "datasets" / "dataset_cpu_subset.yaml"
        sub_cfg = {
            "path": str(sub_dir.resolve().as_posix()),
            "train": "images/train",
            "val": "images/val",
            "test": str((proc_root / "images" / "test").resolve().as_posix()),
            "nc": base_cfg["nc"],
            "names": base_cfg["names"],
        }
        sub_yaml.write_text(yaml.safe_dump(sub_cfg, sort_keys=False), encoding="utf-8")
        data_path = sub_yaml
        print(f"[Train] Created stratified CPU subset YAML at {data_path}")

    model_path = (ROOT_DIR / args.model).resolve() if not Path(args.model).is_absolute() else Path(args.model)
    model = YOLO(str(model_path))

    history: list[dict[str, Any]] = []
    progress_p = Path(args.progress_file) if args.progress_file else None

    def on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        loss_items = getattr(trainer, "tloss", None)
        if loss_items is not None:
            try:
                train_loss = float(loss_items.sum().item()) if hasattr(loss_items, "sum") else float(sum(loss_items))
            except Exception:
                train_loss = 0.0
        else:
            train_loss = 0.0

        metrics = getattr(trainer, "metrics", {}) or {}
        val_loss = float(
            metrics.get("val/box_loss", 0.0)
            + metrics.get("val/cls_loss", 0.0)
            + metrics.get("val/dfl_loss", 0.0)
        )
        map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        precision = float(metrics.get("metrics/precision(B)", 0.0))
        recall = float(metrics.get("metrics/recall(B)", 0.0))

        row = {
            "epoch": epoch_num,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
        history.append(row)

        if progress_p:
            progress_p.parent.mkdir(parents=True, exist_ok=True)
            progress_p.write_text(
                json.dumps(
                    {
                        "current_epoch": epoch_num,
                        "total_epochs": args.epochs,
                        "latest_metrics": row,
                        "history": history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    print(
        f"[Train] Starting YOLO11 training: model={model_path.name}, device={device}, "
        f"epochs={args.epochs}, imgsz={args.imgsz}, batch={batch_size}, optimizer={args.optimizer}"
    )

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch_size,
        optimizer=args.optimizer,
        patience=args.patience,
        device=device,
        seed=args.seed,
        fraction=max(0.01, min(1.0, float(args.fraction))),
        workers=0 if device == "cpu" else 4,
        cache=False,
        resume=args.resume,
        project=str(ROOT_DIR / "results" / "training_runs"),
        name="vehicle_guard_yolo11",
        exist_ok=True,
        augment=True,
        verbose=True,
    )

    save_dir = Path(getattr(results, "save_dir", ROOT_DIR / "results" / "training_runs" / "vehicle_guard_yolo11"))
    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"
    dest_best = ROOT_DIR / "models" / "best.pt"

    if best_src.exists():
        shutil.copy2(best_src, dest_best)
        print(f"[Train] Saved best checkpoint to {dest_best}")
    elif last_src.exists():
        shutil.copy2(last_src, dest_best)
        print(f"[Train] Saved last checkpoint to {dest_best}")

    summary = {
        "base_model": model_path.name,
        "dataset_yaml": str(data_path.name),
        "device": device,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "imgsz": args.imgsz,
        "batch_size": batch_size,
        "optimizer": args.optimizer,
        "subset_mode": bool(args.subset_yaml),
        "history": history,
        "final_metrics": history[-1] if history else {},
        "best_checkpoint": "models/best.pt" if dest_best.exists() else None,
    }
    summary_path = ROOT_DIR / "results" / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _save_loss_chart(history, ROOT_DIR / "results" / "charts" / "training_loss.png")
    print("[Train] Training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
