"""Pydantic v2 schemas for Video."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class VideoCreate(BaseModel):
    """Schema for creating a video record (metadata only — file handled via upload)."""

    dataset_id: int
    activity_label: Optional[str] = None
    athlete_id: Optional[str] = None
    session_id: Optional[str] = None


class VideoRead(BaseModel):
    """Schema for reading a video record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    filename: str
    original_filename: str
    file_size_bytes: Optional[int] = None
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    activity_label: Optional[str] = None
    athlete_id: Optional[str] = None
    session_id: Optional[str] = None
    split: Optional[str] = None
    pose_extracted: bool = False
    uploaded_at: Optional[datetime] = None
