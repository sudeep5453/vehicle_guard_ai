"""YOLO11 custom training orchestration, progress tracking, and checkpoint management."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import config_manager
from backend.database import SessionLocal, TrainingRun
from backend.services.ws_manager import ws_manager

logger = logging.getLogger(__name__)


class TrainingService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._current_run_uid: str | None = None

    def get_checkpoints(self) -> list[dict[str, Any]]:
        checkpoints: list[dict[str, Any]] = []
        for name in ("yolo11n.pt", "yolo11s.pt", "best.pt"):
            p = config_manager.models_dir / name
            checkpoints.append(
                {
                    "name": name,
                    "path": f"models/{name}",
                    "exists": p.exists(),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
                    "active": config_manager.settings.get("active_model", "").endswith(name),
                }
            )
        return checkpoints

    def get_status(self) -> dict[str, Any]:
        db = SessionLocal()
        try:
            runs = (
                db.query(TrainingRun)
                .order_by(TrainingRun.id.desc())
                .limit(10)
                .all()
            )
            latest = runs[0] if runs else None
            return {
                "is_running": self._running,
                "active_run_uid": self._current_run_uid,
                "latest_run": self._serialize_run(latest) if latest else None,
                "recent_runs": [self._serialize_run(r) for r in runs],
                "checkpoints": self.get_checkpoints(),
            }
        finally:
            db.close()

    def _serialize_run(self, r: TrainingRun) -> dict[str, Any]:
        return {
            "run_uid": r.run_uid,
            "base_model": r.base_model,
            "epochs": r.epochs,
            "imgsz": r.imgsz,
            "batch_size": r.batch_size,
            "optimizer": r.optimizer,
            "status": r.status,
            "current_epoch": r.current_epoch,
            "metrics": json.loads(r.metrics_json or "{}"),
            "history": json.loads(r.history_json or "[]"),
            "checkpoint_path": r.checkpoint_path,
            "error_message": r.error_message,
            "started_at": r.started_at.isoformat() if r.started_at else None,
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }

    def start_training(
        self,
        base_model: str = "yolo11n.pt",
        epochs: int = 50,
        imgsz: int = 640,
        batch_size: int | str = "auto",
        optimizer: str = "AdamW",
        patience: int = 10,
        resume: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("A model training run is already active.")

            dataset_yaml = config_manager.datasets_dir / "dataset.yaml"
            if not dataset_yaml.exists():
                raise FileNotFoundError(
                    "datasets/dataset.yaml not found. Prepare dataset before training."
                )

            run_uid = f"train_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self._running = True
            self._current_run_uid = run_uid

        db = SessionLocal()
        try:
            run = TrainingRun(
                run_uid=run_uid,
                base_model=base_model,
                epochs=epochs,
                imgsz=imgsz,
                batch_size=0 if batch_size == "auto" else int(batch_size),
                optimizer=optimizer,
                status="RUNNING",
                current_epoch=0,
            )
            db.add(run)
            db.commit()
        finally:
            db.close()

        threading.Thread(
            target=self._run_training_worker,
            args=(run_uid, base_model, epochs, imgsz, str(batch_size), optimizer, patience, resume),
            daemon=True,
            name=f"yolo-train-{run_uid}",
        ).start()

        return {"started": True, "run_uid": run_uid}

    def _run_training_worker(
        self,
        run_uid: str,
        base_model: str,
        epochs: int,
        imgsz: int,
        batch_size: str,
        optimizer: str,
        patience: int,
        resume: bool,
    ) -> None:
        progress_file = config_manager.results_dir / f"training_progress_{run_uid}.json"
        cmd = [
            sys.executable,
            str(config_manager.root_dir / "training" / "train.py"),
            "--model",
            str(config_manager.models_dir / base_model),
            "--data",
            str(config_manager.datasets_dir / "dataset.yaml"),
            "--epochs",
            str(epochs),
            "--imgsz",
            str(imgsz),
            "--batch",
            batch_size,
            "--optimizer",
            optimizer,
            "--patience",
            str(patience),
            "--progress-file",
            str(progress_file),
        ]
        if resume:
            cmd.append("--resume")

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(config_manager.root_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            last_epoch = -1
            while proc.poll() is None:
                if progress_file.exists():
                    try:
                        prog = json.loads(progress_file.read_text(encoding="utf-8"))
                        cur_ep = int(prog.get("current_epoch", 0))
                        if cur_ep != last_epoch:
                            last_epoch = cur_ep
                            self._update_run_db(
                                run_uid,
                                current_epoch=cur_ep,
                                metrics_json=json.dumps(prog.get("latest_metrics", {})),
                                history_json=json.dumps(prog.get("history", [])),
                            )
                            ws_manager.broadcast_sync(
                                "training",
                                {"type": "progress", "run_uid": run_uid, "data": prog},
                            )
                    except Exception:
                        pass
                threading.Event().wait(1.0)

            out_text, _ = proc.communicate(timeout=10)
            if proc.returncode != 0:
                raise RuntimeError(out_text[-800:] if out_text else f"Exited with code {proc.returncode}")

            final_prog = {}
            if progress_file.exists():
                final_prog = json.loads(progress_file.read_text(encoding="utf-8"))

            best_pt = config_manager.models_dir / "best.pt"
            self._update_run_db(
                run_uid,
                status="COMPLETED",
                current_epoch=int(final_prog.get("current_epoch", epochs)),
                metrics_json=json.dumps(final_prog.get("latest_metrics", {})),
                history_json=json.dumps(final_prog.get("history", [])),
                checkpoint_path="models/best.pt" if best_pt.exists() else None,
                completed_at=datetime.now(timezone.utc),
            )
            ws_manager.broadcast_sync(
                "training",
                {"type": "completed", "run_uid": run_uid, "data": final_prog},
            )
        except Exception as exc:
            logger.exception("Training run %s failed: %s", run_uid, exc)
            self._update_run_db(
                run_uid,
                status="FAILED",
                error_message=str(exc),
                completed_at=datetime.now(timezone.utc),
            )
            ws_manager.broadcast_sync(
                "training", {"type": "error", "run_uid": run_uid, "error": str(exc)}
            )
        finally:
            with self._lock:
                self._running = False
                self._current_run_uid = None

    def _update_run_db(self, run_uid: str, **fields: Any) -> None:
        db = SessionLocal()
        try:
            run = db.query(TrainingRun).filter(TrainingRun.run_uid == run_uid).first()
            if run:
                for k, v in fields.items():
                    setattr(run, k, v)
                db.commit()
        finally:
            db.close()


training_service = TrainingService()
