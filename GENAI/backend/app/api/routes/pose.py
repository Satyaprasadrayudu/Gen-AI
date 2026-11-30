"""Pose extraction routes.

Prefix: /api/pose  (set in main.py)
"""

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal, get_db
from app.models.pose import PoseExtraction
from app.models.video import Video
from app.schemas.pose import PoseExtractionRead
from app.services import pose_service
from app.utils import job_tracker

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Background task helpers
# ---------------------------------------------------------------------------

def _run_pose_extraction(job_id: str, video_id: int) -> None:
    """
    Background thread: run MediaPipe pose extraction, update DB and job tracker.
    Uses its own DB session (threads cannot share FastAPI's request session).
    """
    db: Session = SessionLocal()
    try:
        # Mark job + DB record as running
        job_tracker.update_job(job_id, status="running", message="Extracting pose landmarks…")

        video = db.query(Video).filter(Video.id == video_id).first()
        if not video:
            raise ValueError(f"Video {video_id} not found in DB")

        pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
        if not pose_rec:
            raise ValueError(f"PoseExtraction record for video {video_id} not found")

        pose_rec.status = "running"
        pose_rec.started_at = datetime.utcnow()
        db.commit()

        output_dir = str(settings.storage_dir(f"extracted/{video.dataset_id}/{video_id}"))
        base_name = Path(video.filename).stem

        def _progress(info: dict) -> None:
            pct = info.get("percent", 0)
            job_tracker.update_job(
                job_id,
                progress=pct,
                message=f"Processed {info.get('processed_frames', 0)}/{info.get('total_frames', '?')} frames",
            )

        result = pose_service.extract_pose_from_video(
            video_path=video.file_path,
            output_dir=output_dir,
            base_name=base_name,
            progress_callback=_progress,
        )

        # Update PoseExtraction record
        pose_rec.status = "done"
        pose_rec.total_frames = result["total_frames"]
        pose_rec.valid_frames = result["valid_frames"]
        pose_rec.detection_rate = result["detection_rate"]
        pose_rec.landmark_count = result["landmark_count"]
        pose_rec.output_csv_path = result["csv_path"]
        pose_rec.output_json_path = result["json_path"]
        pose_rec.output_npz_path = result["npz_path"]
        pose_rec.completed_at = datetime.utcnow()

        video.pose_extracted = True
        video.pose_extraction_id = pose_rec.id
        db.commit()

        job_tracker.update_job(
            job_id,
            status="done",
            progress=100,
            message="Pose extraction complete",
            result={
                "video_id": video_id,
                "total_frames": result["total_frames"],
                "valid_frames": result["valid_frames"],
                "detection_rate": result["detection_rate"],
            },
        )
        logger.info("Pose extraction complete for video %d", video_id)

    except Exception as exc:
        logger.exception("Pose extraction failed for video %d", video_id)
        db.rollback()
        # Mark record failed
        try:
            pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
            if pose_rec:
                pose_rec.status = "failed"
                pose_rec.error_message = str(exc)
                pose_rec.completed_at = datetime.utcnow()
                db.commit()
        except Exception:
            pass
        job_tracker.update_job(
            job_id,
            status="failed",
            message="Pose extraction failed",
            error=str(exc),
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/extract/{video_id}", summary="Start pose extraction for a video")
def start_extraction(
    video_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Queue a background pose extraction job for the given video.
    Returns a job_id you can poll via GET /api/jobs/{job_id}.
    """
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    # Prevent duplicate extractions
    existing = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
    if existing:
        if existing.status in ("running", "pending"):
            raise HTTPException(
                status_code=409,
                detail=f"Pose extraction already in progress (status: {existing.status})",
            )
        # Allow re-extraction by deleting old record
        db.delete(existing)
        db.flush()

    pose_rec = PoseExtraction(video_id=video_id, status="pending")
    db.add(pose_rec)
    try:
        db.commit()
        db.refresh(pose_rec)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    job_id = job_tracker.create_job(
        job_type="pose_extraction",
        metadata={"video_id": video_id, "dataset_id": video.dataset_id},
    )

    # CPU-bound work: use a real thread, not asyncio
    thread = threading.Thread(
        target=_run_pose_extraction,
        args=(job_id, video_id),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "video_id": video_id, "pose_extraction_id": pose_rec.id}


@router.get("/status/{video_id}", response_model=PoseExtractionRead, summary="Get extraction status")
def get_extraction_status(video_id: int, db: Session = Depends(get_db)):
    """Return the pose extraction record for a given video."""
    pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
    if not pose_rec:
        raise HTTPException(status_code=404, detail="No pose extraction record found for this video")
    return PoseExtractionRead.model_validate(pose_rec)


@router.get("/{video_id}/data", summary="Preview first 5 frames of extracted landmarks (JSON)")
def get_pose_data_preview(video_id: int, db: Session = Depends(get_db)):
    """
    Return a JSON preview of the first 5 frames from the extracted JSON file.
    """
    pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
    if not pose_rec or pose_rec.status != "done":
        raise HTTPException(status_code=404, detail="Pose extraction not complete or not found")

    json_path = Path(pose_rec.output_json_path)
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Extracted JSON file not found on disk")

    with open(json_path, "r") as f:
        data = json.load(f)

    frames = data.get("frames", [])
    valid_frames = [f for f in frames if f.get("has_pose") and f.get("landmarks")]
    preview_frames = valid_frames[:15] if valid_frames else frames[:15]

    return {
        "video_id": video_id,
        "total_frames": data.get("total_frames"),
        "valid_frames": data.get("valid_frames"),
        "fps": data.get("fps"),
        "frames": frames,
        "preview_frames": preview_frames,
    }


@router.get("/{video_id}/download/csv", summary="Download extracted landmarks CSV")
def download_csv(video_id: int, db: Session = Depends(get_db)):
    """FileResponse for the extracted landmarks CSV."""
    pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
    if not pose_rec or pose_rec.status != "done":
        raise HTTPException(status_code=404, detail="Pose extraction not complete or not found")
    csv_path = Path(pose_rec.output_csv_path)
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="CSV file not found on disk")
    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename=csv_path.name,
    )


@router.get("/{video_id}/download/json", summary="Download extracted landmarks JSON")
def download_json(video_id: int, db: Session = Depends(get_db)):
    """FileResponse for the extracted landmarks JSON."""
    pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
    if not pose_rec or pose_rec.status != "done":
        raise HTTPException(status_code=404, detail="Pose extraction not complete or not found")
    json_path = Path(pose_rec.output_json_path)
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="JSON file not found on disk")
    return FileResponse(
        path=str(json_path),
        media_type="application/json",
        filename=json_path.name,
    )


@router.get("/{video_id}/download/npz", summary="Download extracted landmarks NPZ")
def download_npz(video_id: int, db: Session = Depends(get_db)):
    """FileResponse for the extracted landmarks NPZ (numpy archive)."""
    pose_rec = db.query(PoseExtraction).filter(PoseExtraction.video_id == video_id).first()
    if not pose_rec or pose_rec.status != "done":
        raise HTTPException(status_code=404, detail="Pose extraction not complete or not found")
    npz_path = Path(pose_rec.output_npz_path)
    if not npz_path.exists():
        raise HTTPException(status_code=404, detail="NPZ file not found on disk")
    return FileResponse(
        path=str(npz_path),
        media_type="application/octet-stream",
        filename=npz_path.name,
    )
