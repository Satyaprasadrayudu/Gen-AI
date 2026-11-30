"""Pydantic v2 schemas for PoseExtraction."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class PoseExtractionRead(BaseModel):
    """Schema for reading a pose extraction record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: int
    status: str
    total_frames: Optional[int] = None
    valid_frames: Optional[int] = None
    detection_rate: Optional[float] = None
    landmark_count: Optional[int] = None
    output_csv_path: Optional[str] = None
    output_json_path: Optional[str] = None
    output_npz_path: Optional[str] = None
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
