"""Dataset management, download triggers, and human annotation review endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import DatasetAnnotationItem, get_db
from backend.schemas import AnnotationReviewUpdate, DatasetDownloadRequest
from backend.services.dataset_service import dataset_service

router = APIRouter(prefix="/api", tags=["Datasets"])


@router.get("/datasets")
def get_datasets() -> dict:
    return dataset_service.get_dataset_summary()


@router.post("/datasets/download")
def download_datasets(req: DatasetDownloadRequest) -> dict:
    return dataset_service.trigger_download(
        dataset=req.dataset,
        max_videos=req.max_videos,
        target_frames=req.target_frames,
    )


@router.get("/datasets/annotations")
def list_dataset_annotations(
    review_status: str | None = Query(default=None),
    annotation_origin: str | None = Query(default=None),
    split: str | None = Query(default=None),
    limit: int = Query(default=40, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    if db.query(DatasetAnnotationItem).count() == 0:
        dataset_service.sync_annotations_index_to_db()

    query = db.query(DatasetAnnotationItem)
    if review_status:
        query = query.filter(DatasetAnnotationItem.review_status == review_status)
    if annotation_origin:
        query = query.filter(DatasetAnnotationItem.annotation_origin == annotation_origin)
    if split:
        query = query.filter(DatasetAnnotationItem.split == split)

    total = query.count()
    items = query.order_by(DatasetAnnotationItem.id.asc()).offset(offset).limit(limit).all()
    return {
        "total": total,
        "items": [
            {
                "id": it.id,
                "sample_uid": it.sample_uid,
                "dataset_source": it.dataset_source,
                "split": it.split,
                "image_url": f"/{it.image_path}",
                "label_path": it.label_path,
                "event_label": it.event_label,
                "annotation_origin": it.annotation_origin,
                "object_count": it.object_count,
                "review_status": it.review_status,
                "reviewer_notes": it.reviewer_notes,
            }
            for it in items
        ],
    }


@router.patch("/datasets/annotations/{item_id}")
def update_dataset_annotation(
    item_id: int, req: AnnotationReviewUpdate, db: Session = Depends(get_db)
) -> dict:
    item = db.query(DatasetAnnotationItem).filter(DatasetAnnotationItem.id == item_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Annotation item not found.")

    item.event_label = req.event_label
    item.review_status = req.review_status
    item.reviewer_notes = req.reviewer_notes
    if req.review_status == "APPROVED":
        item.annotation_origin = "human_reviewed"
    db.commit()
    db.refresh(item)
    return {
        "id": item.id,
        "sample_uid": item.sample_uid,
        "event_label": item.event_label,
        "annotation_origin": item.annotation_origin,
        "review_status": item.review_status,
        "reviewer_notes": item.reviewer_notes,
    }
