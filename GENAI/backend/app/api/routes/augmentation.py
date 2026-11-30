"""Traditional Augmentation API routes."""

import json
import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.dataset import Dataset
from app.ml.preprocessing.augmentation import (
    AUGMENTATION_REGISTRY,
    augment_dataset,
    augment_sequence,
)

logger = logging.getLogger(__name__)
router = APIRouter()


class AugmentationApplyRequest(BaseModel):
    dataset_id: int
    config: Dict[str, Any]
    multiplier: int = 1
    random_seed: int = 42


@router.get("/methods")
def list_methods():
    """List all available traditional augmentation methods with parameter docs."""
    return [
        {
            "name": "translate",
            "category": "spatial",
            "description": "Translates all (x, y) coordinates by a random 2D displacement.",
            "params": {"max_shift": {"type": "float", "default": 0.05, "min": 0.01, "max": 0.2}},
        },
        {
            "name": "scale",
            "category": "spatial",
            "description": "Scales skeleton coordinates around the centroid (body size variation).",
            "params": {
                "min_scale": {"type": "float", "default": 0.9, "min": 0.5, "max": 1.0},
                "max_scale": {"type": "float", "default": 1.1, "min": 1.0, "max": 1.5},
            },
        },
        {
            "name": "rotate_2d",
            "category": "spatial",
            "description": "Rotates skeleton around centroid in 2D image plane. Does NOT simulate 3D camera angles.",
            "params": {"max_angle_deg": {"type": "float", "default": 15.0, "min": 1.0, "max": 45.0}},
        },
        {
            "name": "add_landmark_noise",
            "category": "noise",
            "description": "Adds independent Gaussian noise to all landmark coordinates.",
            "params": {"std": {"type": "float", "default": 0.01, "min": 0.001, "max": 0.05}},
        },
        {
            "name": "temporal_speed",
            "category": "temporal",
            "description": "Resamples sequence along time axis to simulate faster/slower athlete movement.",
            "params": {
                "min_factor": {"type": "float", "default": 0.8, "min": 0.5, "max": 1.0},
                "max_factor": {"type": "float", "default": 1.2, "min": 1.0, "max": 1.8},
            },
        },
        {
            "name": "temporal_crop",
            "category": "temporal",
            "description": "Crops a random temporal segment and stretches back to original sequence length.",
            "params": {"min_keep": {"type": "float", "default": 0.7, "min": 0.4, "max": 0.95}},
        },
        {
            "name": "temporal_warp",
            "category": "temporal",
            "description": "Applies smooth non-linear time warping (e.g. accelerating through movement).",
            "params": {
                "num_knots": {"type": "int", "default": 4, "min": 2, "max": 8},
                "sigma": {"type": "float", "default": 0.1, "min": 0.02, "max": 0.3},
            },
        },
        {
            "name": "drop_frames",
            "category": "temporal",
            "description": "Randomly drops frames and linearly interpolates over missing timesteps.",
            "params": {"drop_prob": {"type": "float", "default": 0.1, "min": 0.05, "max": 0.3}},
        },
        {
            "name": "mask_landmarks",
            "category": "occlusion",
            "description": "Zeroes out selected landmark tracks to simulate joint occlusions.",
            "params": {"mask_prob": {"type": "float", "default": 0.1, "min": 0.05, "max": 0.3}},
        },
    ]


@router.post("/apply")
def apply_augmentation(req: AugmentationApplyRequest, db: Session = Depends(get_db)):
    """Apply traditional augmentation to a dataset's prepared sequences."""
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    seq_path = Path(settings.STORAGE_ROOT) / "extracted" / str(req.dataset_id) / "sequences.npz"
    if not seq_path.exists():
        raise HTTPException(
            status_code=400,
            detail="No prepared sequences found for this dataset. Please run Motion Sequence Preparation first.",
        )

    data = np.load(str(seq_path), allow_pickle=True)
    sequences = data["sequences"]
    labels = data["labels"]
    splits = data["splits"] if "splits" in data else np.array(["train"] * len(sequences))

    # CRITICAL: Augment only the training split to prevent test leakage
    train_mask = splits == "train"
    if not train_mask.any():
        train_mask = np.ones(len(sequences), dtype=bool)

    X_train = sequences[train_mask]
    y_train = labels[train_mask]

    aug_X_train, aug_y_train = augment_dataset(
        X_train,
        y_train,
        config=req.config,
        multiplier=req.multiplier,
        random_seed=req.random_seed,
    )

    # Save augmented dataset
    out_dir = Path(settings.STORAGE_ROOT) / "extracted" / str(req.dataset_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    aug_path = out_dir / "sequences_traditional_augmented.npz"

    np.savez(
        str(aug_path),
        augmented_train_sequences=aug_X_train,
        augmented_train_labels=aug_y_train,
        config=json.dumps(req.config),
        original_train_count=int(train_mask.sum()),
        total_augmented_train_count=int(len(aug_X_train)),
    )

    return {
        "dataset_id": req.dataset_id,
        "original_train_count": int(train_mask.sum()),
        "total_augmented_train_count": int(len(aug_X_train)),
        "multiplier": req.multiplier,
        "config_applied": req.config,
        "saved_path": str(aug_path),
    }

