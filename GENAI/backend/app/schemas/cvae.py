"""Pydantic v2 schemas for CVAE training runs and generation."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, field_validator


class CVAERunCreate(BaseModel):
    """Schema for creating a new CVAE training run."""

    dataset_id: int
    name: str
    latent_dim: int = 64
    sequence_length: int = 30
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    beta: float = 1.0
    random_seed: int = 42
    hidden_dim: int = 256


class CVAERunRead(BaseModel):
    """Schema for reading a CVAE training run record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    name: str
    status: str
    latent_dim: int
    sequence_length: int
    epochs: int
    batch_size: int
    learning_rate: float
    beta: float
    random_seed: int
    hidden_dim: int
    num_classes: int
    best_val_loss: Optional[float] = None
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None
    training_history: Optional[List[Dict[str, Any]]] = None
    checkpoint_path: Optional[str] = None
    available_labels: Optional[List[str]] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    error_message: Optional[str] = None

    @field_validator("training_history", mode="before")
    @classmethod
    def parse_training_history(cls, v):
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


class GenerateRequest(BaseModel):
    """Request schema for generating synthetic sequences from a trained CVAE."""

    cvae_run_id: int
    activity_label: str
    n_samples: int = 10
    temperature: float = 1.0
    random_seed: Optional[int] = None


class GeneratedSequenceRead(BaseModel):
    """Schema for reading a generated sequence batch record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    cvae_run_id: int
    activity_label: Optional[str] = None
    count: int
    sequence_length: int
    latent_dim: int
    random_seed: Optional[int] = None
    npz_path: Optional[str] = None
    csv_path: Optional[str] = None
    validation_passed: Optional[bool] = None
    validation_notes: Optional[str] = None
    created_at: Optional[datetime] = None
