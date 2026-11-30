"""Video upload and management routes.

Prefix: /api/videos  (set in main.py)
"""

import io
import logging
import uuid
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.video import Video
from app.schemas.video import VideoRead

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi"}
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB


def _probe_video(file_path: str) -> dict:
    """Use OpenCV to probe basic video metadata."""
    cap = cv2.VideoCapture(file_path)
    metadata: dict = {
        "fps": None,
        "frame_count": None,
        "duration_seconds": None,
        "width": None,
        "height": None,
    }
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
        duration = (frame_count / fps) if fps and frame_count else None
        metadata = {
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": duration,
            "width": width,
            "height": height,
        }
        cap.release()
    return metadata


@router.post("/upload", response_model=VideoRead, status_code=201, summary="Upload a video file")
async def upload_video(
    file: UploadFile = File(...),
    dataset_id: int = Form(...),
    activity_label: Optional[str] = Form(None),
    athlete_id: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """
    Upload a video file and create a Video record.

    - Accepts .mp4, .mov, .avi up to 500 MB.
    - Probes video metadata via OpenCV.
    - Saves file to storage/uploads/{dataset_id}/{uuid_filename}.
    """
    # Validate extension
    original_filename = file.filename or "upload"
    suffix = Path(original_filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Read file content and validate size
    content = await file.read()
    file_size = len(content)
    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File size {file_size} bytes exceeds 500 MB limit.",
        )

    # Build save path
    upload_dir = settings.storage_dir(f"uploads/{dataset_id}")
    unique_name = f"{uuid.uuid4().hex}{suffix}"
    save_path = upload_dir / unique_name

    try:
        save_path.write_bytes(content)
    except OSError as exc:
        logger.exception("Failed to write uploaded file")
        raise HTTPException(status_code=500, detail=f"File write error: {exc}") from exc

    # Probe metadata
    meta = _probe_video(str(save_path))

    # Create DB record
    video = Video(
        dataset_id=dataset_id,
        filename=unique_name,
        original_filename=original_filename,
        file_path=str(save_path),
        file_size_bytes=file_size,
        fps=meta["fps"],
        frame_count=meta["frame_count"],
        duration_seconds=meta["duration_seconds"],
        width=meta["width"],
        height=meta["height"],
        activity_label=activity_label,
        athlete_id=athlete_id,
        session_id=session_id,
        pose_extracted=False,
    )
    db.add(video)
    try:
        db.commit()
        db.refresh(video)
    except Exception as exc:
        db.rollback()
        # Clean up saved file
        save_path.unlink(missing_ok=True)
        logger.exception("Failed to create Video DB record")
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    return VideoRead.model_validate(video)


@router.get("/dataset/{dataset_id}", response_model=List[VideoRead], summary="List videos in a dataset")
def list_videos(dataset_id: int, db: Session = Depends(get_db)):
    """Return all videos belonging to a specific dataset."""
    videos = (
        db.query(Video)
        .filter(Video.dataset_id == dataset_id)
        .order_by(Video.uploaded_at.desc())
        .all()
    )
    return [VideoRead.model_validate(v) for v in videos]


@router.get("/{video_id}", response_model=VideoRead, summary="Get a single video")
def get_video(video_id: int, db: Session = Depends(get_db)):
    """Return a single video record by ID."""
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return VideoRead.model_validate(video)


@router.delete("/{video_id}", status_code=204, summary="Delete a video")
def delete_video(video_id: int, db: Session = Depends(get_db)):
    """Delete a video record and its file from disk."""
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    file_path = Path(video.file_path)
    try:
        db.delete(video)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to delete video %d", video_id)
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    # Remove file from disk (best-effort)
    if file_path.exists():
        try:
            file_path.unlink()
        except OSError:
            logger.warning("Could not delete file: %s", file_path)


@router.get("/{video_id}/thumbnail", summary="Get a JPEG thumbnail of the first frame")
def get_thumbnail(video_id: int, db: Session = Depends(get_db)):
    """
    Return a JPEG thumbnail of frame 0 from the video.
    Uses OpenCV to decode the first frame.
    """
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    file_path = Path(video.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found on disk")

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Cannot open video file")

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise HTTPException(status_code=500, detail="Cannot read first frame from video")

    # Resize thumbnail (max 320px wide) for bandwidth efficiency
    h, w = frame.shape[:2]
    if w > 320:
        scale = 320 / w
        frame = cv2.resize(frame, (320, int(h * scale)), interpolation=cv2.INTER_AREA)

    success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode thumbnail")

    return Response(content=bytes(buffer), media_type="image/jpeg")
