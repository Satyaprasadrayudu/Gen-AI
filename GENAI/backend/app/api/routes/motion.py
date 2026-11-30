"""Motion sequence preparation routes.

Prefix: /api/motion  (set in main.py)
"""

import logging
from collections import Counter
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.pose import PoseExtraction
from app.models.video import Video
from pydantic import BaseModel, Field
from app.services.pose_service import normalize_sequences, prepare_sequences

logger = logging.getLogger(__name__)
router = APIRouter()


class PrepareMotionRequest(BaseModel):
    dataset_id: int
    sequence_length: int = 30
    step: int = 15
    features: List[str] = Field(default_factory=lambda: ["x", "y", "z"])
    normalize: bool = True


@router.post("/prepare", summary="Prepare motion sequences from extracted videos")
def prepare_motion_sequences(
    payload: PrepareMotionRequest,
    db: Session = Depends(get_db),
):
    """
    For every video in the dataset with pose_extracted=True, load the NPZ file,
    build overlapping sequences, optionally normalize, and save a combined
    sequences.npz to storage/extracted/{dataset_id}/sequences.npz.

    Returns a summary: n_sequences, n_classes, class_distribution.
    """
    dataset_id = payload.dataset_id
    sequence_length = payload.sequence_length
    step = payload.step
    features = payload.features or ["x", "y", "z"]
    normalize = payload.normalize

    # Validate features
    valid_features = {"x", "y", "z", "visibility"}
    for f in features:
        if f not in valid_features:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid feature '{f}'. Choose from: {valid_features}",
            )

    # Load all extracted videos
    videos = (
        db.query(Video)
        .filter(Video.dataset_id == dataset_id, Video.pose_extracted == True)  # noqa: E712
        .all()
    )
    if not videos:
        raise HTTPException(
            status_code=404,
            detail="No videos with completed pose extraction found for this dataset.",
        )

    all_sequences: List[np.ndarray] = []
    all_labels: List[int] = []

    # Build label map from activity labels present
    label_set: List[str] = sorted(
        {v.activity_label for v in videos if v.activity_label}
    )
    if not label_set:
        label_set = ["unknown"]

    label_map = {lbl: idx for idx, lbl in enumerate(label_set)}

    for video in videos:
        pose_rec = (
            db.query(PoseExtraction)
            .filter(PoseExtraction.video_id == video.id, PoseExtraction.status == "done")
            .first()
        )
        if not pose_rec or not pose_rec.output_npz_path:
            logger.warning("Skipping video %d — no NPZ available", video.id)
            continue

        npz_path = Path(pose_rec.output_npz_path)
        if not npz_path.exists():
            logger.warning("NPZ file missing for video %d: %s", video.id, npz_path)
            continue

        try:
            seqs = prepare_sequences(
                str(npz_path),
                sequence_length=sequence_length,
                step=step,
                features=tuple(features),
            )
        except Exception as exc:
            logger.warning("prepare_sequences failed for video %d: %s", video.id, exc)
            continue

        if seqs.shape[0] == 0:
            logger.warning("Video %d produced 0 sequences", video.id)
            continue

        if normalize:
            try:
                seqs = normalize_sequences(seqs)
            except Exception as exc:
                logger.warning("normalize_sequences failed for video %d: %s", video.id, exc)

        activity = video.activity_label if video.activity_label in label_map else "unknown"
        label_idx = label_map.get(activity, 0)

        all_sequences.append(seqs)
        all_labels.extend([label_idx] * seqs.shape[0])

    if not all_sequences:
        raise HTTPException(
            status_code=422,
            detail="No sequences could be prepared. Check that NPZ files exist for extracted videos.",
        )

    combined = np.concatenate(all_sequences, axis=0)  # [N, seq_len, 33, features]
    labels_arr = np.array(all_labels, dtype=np.int32)

    # Save combined sequences
    out_dir = settings.storage_dir(f"extracted/{dataset_id}")
    out_path = out_dir / "sequences.npz"
    np.savez(
        str(out_path),
        sequences=combined,
        labels=labels_arr,
        label_map=np.array([f"{k}:{v}" for k, v in label_map.items()]),
        sequence_length=np.array(sequence_length),
        features=np.array(features),
        normalized=np.array(normalize),
    )

    class_distribution = {
        label_set[idx]: int(count)
        for idx, count in Counter(all_labels).items()
    }

    return {
        "dataset_id": dataset_id,
        "n_sequences": int(combined.shape[0]),
        "n_classes": len(label_set),
        "class_labels": label_set,
        "label_map": label_map,
        "class_distribution": class_distribution,
        "shape": list(combined.shape),
        "sequence_length": sequence_length,
        "features": features,
        "normalized": normalize,
        "sequences_npz": str(out_path),
    }


@router.get("/dataset/{dataset_id}/sequences", summary="Info about prepared sequences")
def get_sequences_info(dataset_id: int):
    """
    Return metadata about the prepared sequences.npz for this dataset
    without loading the full array into memory.
    """
    out_path = Path(settings.storage_dir(f"extracted/{dataset_id}")) / "sequences.npz"
    if not out_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No prepared sequences found. Run POST /api/motion/prepare first.",
        )

    try:
        data = np.load(str(out_path), allow_pickle=True)
        sequences = data["sequences"]
        labels = data["labels"]

        # Parse label_map whether it is JSON string, array of "k:v", or dict
        label_map: dict = {}
        if "label_map" in data:
            raw_map = data["label_map"]
            if isinstance(raw_map, np.ndarray) and raw_map.ndim == 0:
                raw_map = raw_map.item()
            if isinstance(raw_map, str):
                try:
                    label_map = json.loads(raw_map)
                except Exception:
                    pass
            elif isinstance(raw_map, dict):
                label_map = raw_map
            elif isinstance(raw_map, (list, np.ndarray)):
                for entry in raw_map:
                    parts = str(entry).split(":", 1)
                    if len(parts) == 2:
                        label_map[parts[0]] = int(parts[1])

        if not label_map and len(labels) > 0:
            unique_labels = np.unique(labels)
            label_map = {f"class_{u}": int(u) for u in unique_labels}

        class_distribution = {
            k: int((labels == v).sum()) for k, v in label_map.items()
        }

        return {
            "dataset_id": dataset_id,
            "n_sequences": int(sequences.shape[0]),
            "shape": list(sequences.shape),
            "n_classes": len(label_map),
            "label_map": label_map,
            "class_distribution": class_distribution,
            "sequence_length": int(data["sequence_length"]) if "sequence_length" in data else None,
            "features": data["features"].tolist() if "features" in data else None,
            "normalized": bool(data["normalized"]) if "normalized" in data else None,
            "file_path": str(out_path),
        }
    except Exception as exc:
        logger.exception("Failed to read sequences.npz for dataset %d", dataset_id)
        raise HTTPException(status_code=500, detail=f"Error reading sequences file: {exc}") from exc


@router.get("/dataset/{dataset_id}/sequences/download", summary="Download prepared sequences NPZ")
def download_sequences(dataset_id: int):
    """Download the prepared sequences.npz for a dataset."""
    out_path = Path(settings.storage_dir(f"extracted/{dataset_id}")) / "sequences.npz"
    if not out_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No prepared sequences found. Run POST /api/motion/prepare first.",
        )
    return FileResponse(
        path=str(out_path),
        media_type="application/octet-stream",
        filename=f"dataset_{dataset_id}_sequences.npz",
    )
