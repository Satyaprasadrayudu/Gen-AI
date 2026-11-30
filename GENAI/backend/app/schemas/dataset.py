"""Pydantic v2 schemas for Dataset."""

import json
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, field_validator


class DatasetCreate(BaseModel):
    """Schema for creating a new dataset."""

    name: str
    description: Optional[str] = None
    sport: Optional[str] = None
    activity_labels: Optional[List[str]] = None


class DatasetUpdate(BaseModel):
    """Schema for partially updating a dataset."""

    name: Optional[str] = None
    description: Optional[str] = None
    sport: Optional[str] = None
    activity_labels: Optional[List[str]] = None


class DatasetRead(BaseModel):
    """Schema for reading a dataset, including computed fields."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: Optional[str] = None
    sport: Optional[str] = None
    activity_labels: Optional[List[str]] = None
    created_at: Optional[datetime] = None
    video_count: int = 0

    @field_validator("activity_labels", mode="before")
    @classmethod
    def parse_activity_labels(cls, v):
        """Parse JSON string stored in DB to a Python list."""
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return parsed
            except (json.JSONDecodeError, ValueError):
                pass
            return []
        return v
