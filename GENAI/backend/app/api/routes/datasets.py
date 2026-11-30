"""Dataset CRUD routes.

Prefix: /api/datasets  (set in main.py)
"""

import json
import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.dataset import Dataset
from app.models.video import Video
from app.schemas.dataset import DatasetCreate, DatasetRead, DatasetUpdate

logger = logging.getLogger(__name__)
router = APIRouter()


def _dataset_to_read(dataset: Dataset, db: Session) -> DatasetRead:
    """Convert ORM Dataset to DatasetRead, adding video_count."""
    video_count = db.query(Video).filter(Video.dataset_id == dataset.id).count()
    obj = DatasetRead.model_validate(dataset)
    obj.video_count = video_count
    return obj


@router.post("/", response_model=DatasetRead, status_code=201, summary="Create a dataset")
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)):
    """Create a new dataset record."""
    activity_labels_json: Optional[str] = None
    if payload.activity_labels is not None:
        activity_labels_json = json.dumps(payload.activity_labels)

    dataset = Dataset(
        name=payload.name,
        description=payload.description,
        sport=payload.sport,
        activity_labels=activity_labels_json,
    )
    db.add(dataset)
    try:
        db.commit()
        db.refresh(dataset)
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to create dataset")
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    return _dataset_to_read(dataset, db)


@router.get("/", response_model=List[DatasetRead], summary="List all datasets")
def list_datasets(db: Session = Depends(get_db)):
    """Return all datasets with their video counts."""
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return [_dataset_to_read(ds, db) for ds in datasets]


@router.get("/{dataset_id}", response_model=DatasetRead, summary="Get a single dataset")
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    """Return a single dataset by ID."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return _dataset_to_read(dataset, db)


@router.put("/{dataset_id}", response_model=DatasetRead, summary="Update a dataset")
def update_dataset(
    dataset_id: int,
    payload: DatasetUpdate,
    db: Session = Depends(get_db),
):
    """Partially update a dataset record."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    if payload.name is not None:
        dataset.name = payload.name
    if payload.description is not None:
        dataset.description = payload.description
    if payload.sport is not None:
        dataset.sport = payload.sport
    if payload.activity_labels is not None:
        dataset.activity_labels = json.dumps(payload.activity_labels)

    try:
        db.commit()
        db.refresh(dataset)
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to update dataset %d", dataset_id)
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    return _dataset_to_read(dataset, db)


@router.delete("/{dataset_id}", status_code=204, summary="Delete a dataset")
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    """Delete a dataset and all its related records (cascade)."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        db.delete(dataset)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to delete dataset %d", dataset_id)
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc
