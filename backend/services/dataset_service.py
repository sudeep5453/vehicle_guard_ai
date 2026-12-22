"""Dataset manifest inspection, annotation review syncing, and download orchestration."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from backend.config import config_manager
from backend.database import DatasetAnnotationItem, SessionLocal

logger = logging.getLogger(__name__)


class DatasetService:
    def __init__(self) -> None:
        self._download_lock = threading.Lock()
        self._download_state: dict[str, Any] = {
            "running": False,
            "dataset": None,
            "last_message": "Idle",
            "last_error": None,
        }

    def get_dataset_summary(self) -> dict[str, Any]:
        manifest_path = config_manager.datasets_dir / "manifests" / "dataset_manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse dataset manifest: %s", exc)

        # Count processed images & labels on disk dynamically
        processed_dir = config_manager.datasets_dir / "processed"
        splits: dict[str, dict[str, int]] = {}
        total_images = 0
        total_labels = 0
        for split in ("train", "val", "test"):
            img_dir = processed_dir / "images" / split
            lbl_dir = processed_dir / "labels" / split
            n_img = len(list(img_dir.glob("*.*"))) if img_dir.exists() else 0
            n_lbl = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
            splits[split] = {"images": n_img, "labels": n_lbl}
            total_images += n_img
            total_labels += n_lbl

        db = SessionLocal()
        try:
            total_reviews = db.query(DatasetAnnotationItem).count()
            approved = (
                db.query(DatasetAnnotationItem)
                .filter(DatasetAnnotationItem.review_status == "APPROVED")
                .count()
            )
            pending = (
                db.query(DatasetAnnotationItem)
                .filter(DatasetAnnotationItem.review_status == "PENDING")
                .count()
            )
        finally:
            db.close()

        return {
            "manifest": manifest,
            "splits": splits,
            "total_processed_images": total_images,
            "total_processed_labels": total_labels,
            "review_stats": {
                "total_indexed": total_reviews,
                "approved": approved,
                "pending": pending,
            },
            "download_state": dict(self._download_state),
        }

    def trigger_download(
        self, dataset: str = "demo", max_videos: int = 3, target_frames: int = 1500
    ) -> dict[str, Any]:
        if self._download_state["running"]:
            return {"started": False, "message": "Dataset download already in progress.", "state": self._download_state}

        def _worker() -> None:
            with self._download_lock:
                self._download_state.update(
                    {
                        "running": True,
                        "dataset": dataset,
                        "last_message": f"Running download & preparation for '{dataset}'...",
                        "last_error": None,
                    }
                )
                try:
                    script_dl = config_manager.root_dir / "scripts" / "download_datasets.py"
                    script_prep = config_manager.root_dir / "scripts" / "prepare_dataset.py"
                    cmd1 = [
                        sys.executable,
                        str(script_dl),
                        "--dataset",
                        dataset,
                        "--max-videos",
                        str(max_videos),
                    ]
                    res1 = subprocess.run(
                        cmd1,
                        cwd=str(config_manager.root_dir),
                        capture_output=True,
                        text=True,
                        timeout=1800,
                    )
                    if res1.returncode != 0:
                        raise RuntimeError(res1.stderr[-600:] or res1.stdout[-600:])

                    cmd2 = [
                        sys.executable,
                        str(script_prep),
                        "--target-frames",
                        str(target_frames),
                    ]
                    res2 = subprocess.run(
                        cmd2,
                        cwd=str(config_manager.root_dir),
                        capture_output=True,
                        text=True,
                        timeout=1800,
                    )
                    if res2.returncode != 0:
                        raise RuntimeError(res2.stderr[-600:] or res2.stdout[-600:])

                    self.sync_annotations_index_to_db()
                    self._download_state.update(
                        {
                            "running": False,
                            "last_message": f"Completed dataset '{dataset}' acquisition and preparation.",
                        }
                    )
                except Exception as exc:
                    logger.error("Dataset job failed: %s", exc)
                    self._download_state.update(
                        {
                            "running": False,
                            "last_error": str(exc),
                            "last_message": "Dataset job failed.",
                        }
                    )

        threading.Thread(target=_worker, daemon=True, name="dataset-download").start()
        return {"started": True, "message": "Dataset task launched.", "state": dict(self._download_state)}

    def sync_annotations_index_to_db(self, limit: int = 500) -> int:
        """Index processed dataset items into SQLite for the Annotation Review UI."""
        manifest_path = config_manager.datasets_dir / "manifests" / "dataset_manifest.json"
        if not manifest_path.exists():
            return 0

        events_file = config_manager.datasets_dir / "processed" / "events" / "events_index.json"
        events_by_sample: dict[str, dict[str, Any]] = {}
        if events_file.exists():
            try:
                data = json.loads(events_file.read_text(encoding="utf-8"))
                for item in data if isinstance(data, list) else data.get("events", []):
                    if "sample_uid" in item:
                        events_by_sample[item["sample_uid"]] = item
            except Exception:
                pass

        db = SessionLocal()
        inserted = 0
        try:
            processed_img_root = config_manager.datasets_dir / "processed" / "images"
            per_split_cap = max(10, limit // 3)
            for split in ("train", "val", "test"):
                sdir = processed_img_root / split
                if not sdir.exists():
                    continue
                split_inserted = 0
                all_imgs = sorted(sdir.glob("*.jpg"))
                step = max(1, len(all_imgs) // per_split_cap)
                for img_p in all_imgs[::step][:per_split_cap]:
                    sample_uid = f"{split}/{img_p.stem}"
                    exists = (
                        db.query(DatasetAnnotationItem)
                        .filter(DatasetAnnotationItem.sample_uid == sample_uid)
                        .first()
                    )
                    if exists:
                        continue
                    lbl_p = config_manager.datasets_dir / "processed" / "labels" / split / f"{img_p.stem}.txt"
                    obj_cnt = 0
                    if lbl_p.exists():
                        obj_cnt = len([ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()])

                    ev = events_by_sample.get(sample_uid, {})
                    origin = ev.get("annotation_origin")
                    if not origin:
                        if img_p.stem.startswith("demo_"):
                            origin = "synthetic_demo"
                        elif "meva" in img_p.stem.lower() or "virat" in img_p.stem.lower():
                            origin = "dataset_original"
                        else:
                            origin = "pseudo_label"

                    source = ev.get("dataset_source") or (
                        "MEVA" if "meva" in img_p.stem.lower()
                        else "VIRAT" if "virat" in img_p.stem.lower()
                        else "DEMO"
                    )

                    rec = DatasetAnnotationItem(
                        sample_uid=sample_uid,
                        dataset_source=source,
                        split=split,
                        image_path=img_p.relative_to(config_manager.root_dir).as_posix(),
                        label_path=(
                            lbl_p.relative_to(config_manager.root_dir).as_posix()
                            if lbl_p.exists()
                            else None
                        ),
                        event_label=ev.get("event_label", "Unknown activity"),
                        annotation_origin=origin,
                        object_count=obj_cnt,
                        review_status="APPROVED" if origin == "dataset_original" else "PENDING",
                    )
                    db.add(rec)
                    inserted += 1
                    split_inserted += 1
                    if split_inserted >= per_split_cap:
                        break
            db.commit()
        finally:
            db.close()
        return inserted


dataset_service = DatasetService()
