"""Download pretrained YOLO11 and Intel DPT-Large models into the local models directory.

Usage:
    python scripts/download_models.py [--all | --yolo | --dpt]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / "configs" / ".ultralytics"))
MODELS_DIR = ROOT_DIR / "models"


def check_disk_space(min_gb: float = 4.0) -> None:
    usage = shutil.disk_usage(ROOT_DIR)
    free_gb = usage.free / (1024**3)
    if free_gb < min_gb:
        raise RuntimeError(
            f"Insufficient disk space: {free_gb:.2f} GB free, need at least {min_gb:.2f} GB."
        )
    print(f"[Disk] Available space: {free_gb:.2f} GB")


def download_yolo_models(models: list[str] | None = None) -> dict[str, str]:
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    targets = models or ["yolo11n.pt", "yolo11s.pt", "yolo11n-pose.pt"]
    results: dict[str, str] = {}

    for weight_name in targets:
        dest = MODELS_DIR / weight_name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"[YOLO] Already present: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
            results[weight_name] = str(dest)
            continue

        print(f"[YOLO] Downloading {weight_name} via Ultralytics...")
        prev_cwd = Path.cwd()
        try:
            os.chdir(MODELS_DIR)
            model = YOLO(weight_name)
            del model
        finally:
            os.chdir(prev_cwd)

        if not dest.exists():
            # Ultralytics may save in current dir or weights cache; verify
            raise FileNotFoundError(f"Expected {dest} after Ultralytics download, but not found.")
        print(f"[YOLO] Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        results[weight_name] = str(dest)

    return results


def download_dpt_model(model_id: str = "Intel/dpt-large") -> str:
    from transformers import DPTForDepthEstimation, DPTImageProcessor

    local_dir = MODELS_DIR / "dpt-large"
    local_dir.mkdir(parents=True, exist_ok=True)

    config_file = local_dir / "config.json"
    weights_exist = any(
        (local_dir / fname).exists()
        for fname in ("model.safetensors", "pytorch_model.bin")
    )

    if config_file.exists() and weights_exist:
        print(f"[DPT] Already present at {local_dir}")
        return str(local_dir)

    print(f"[DPT] Downloading {model_id} from Hugging Face...")
    processor = DPTImageProcessor.from_pretrained(model_id)
    model = DPTForDepthEstimation.from_pretrained(model_id)
    processor.save_pretrained(local_dir)
    model.save_pretrained(local_dir)
    print(f"[DPT] Saved {model_id} locally to {local_dir}")
    return str(local_dir)


def verify_models() -> dict[str, bool]:
    status = {
        "yolo11n.pt": (MODELS_DIR / "yolo11n.pt").exists(),
        "yolo11s.pt": (MODELS_DIR / "yolo11s.pt").exists(),
        "yolo11n-pose.pt": (MODELS_DIR / "yolo11n-pose.pt").exists(),
        "best.pt": (MODELS_DIR / "best.pt").exists(),
        "dpt-large": (
            (MODELS_DIR / "dpt-large" / "config.json").exists()
            and (
                (MODELS_DIR / "dpt-large" / "model.safetensors").exists()
                or (MODELS_DIR / "dpt-large" / "pytorch_model.bin").exists()
            )
        ),
    }
    print("\n[Model Verification]")
    for k, v in status.items():
        print(f"  - {k}: {'OK' if v else 'MISSING'}")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained models for Vehicle Guard AI.")
    parser.add_argument("--yolo", action="store_true", help="Download YOLO11n, YOLO11s, and YOLO11n-Pose weights.")
    parser.add_argument("--pose", action="store_true", help="Download YOLO11n-Pose weights.")
    parser.add_argument("--dpt", action="store_true", help="Download Intel/dpt-large weights.")
    parser.add_argument("--all", action="store_true", help="Download all pretrained models (default).")
    args = parser.parse_args()

    run_all = args.all or (not args.yolo and not args.pose and not args.dpt)
    check_disk_space(min_gb=3.0)

    if run_all or args.yolo:
        download_yolo_models(["yolo11n.pt", "yolo11s.pt", "yolo11n-pose.pt"])
    elif args.pose:
        download_yolo_models(["yolo11n-pose.pt"])

    if run_all or args.dpt:
        download_dpt_model("Intel/dpt-large")

    verify_models()
    return 0


if __name__ == "__main__":
    sys.exit(main())
