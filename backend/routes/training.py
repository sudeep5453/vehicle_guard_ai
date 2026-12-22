"""Model training launch, status polling, and checkpoint selection routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.config import config_manager
from backend.schemas import CheckpointSelectRequest, TrainingStartRequest
from backend.services.detection_service import detection_service
from backend.services.training_service import training_service

router = APIRouter(prefix="/api", tags=["Training"])


@router.post("/training/start")
def start_training(req: TrainingStartRequest) -> dict:
    try:
        return training_service.start_training(
            base_model=req.base_model,
            epochs=req.epochs,
            imgsz=req.imgsz,
            batch_size=req.batch_size,
            optimizer=req.optimizer,
            patience=req.patience,
            resume=req.resume,
        )
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/training/status")
def get_training_status() -> dict:
    return training_service.get_status()


@router.get("/training/checkpoints")
def list_checkpoints() -> dict:
    return {"checkpoints": training_service.get_checkpoints()}


@router.post("/training/select")
def select_checkpoint(req: CheckpointSelectRequest) -> dict:
    model_path = config_manager.models_dir / req.model_name
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint '{req.model_name}' does not exist in models/.")
    rel_path = f"models/{req.model_name}"
    config_manager.update_settings(
        {
            "active_model": rel_path,
            "use_custom_if_available": req.model_name == "best.pt",
        }
    )
    detection_service.reload_model(str(model_path))
    return {"selected": rel_path, "checkpoints": training_service.get_checkpoints()}
