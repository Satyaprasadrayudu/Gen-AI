"""Pydantic v2 schemas for Experiments and EvaluationResults."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, field_validator


class EvaluationResultRead(BaseModel):
    """Schema for reading an evaluation result record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    experiment_id: int
    accuracy: Optional[float] = None
    precision_macro: Optional[float] = None
    recall_macro: Optional[float] = None
    f1_macro: Optional[float] = None
    train_samples: Optional[int] = None
    test_samples: Optional[int] = None
    per_class_metrics: Optional[Dict[str, Any]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None
    created_at: Optional[datetime] = None

    @field_validator("per_class_metrics", mode="before")
    @classmethod
    def parse_per_class_metrics(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return None
        return v

    @field_validator("confusion_matrix", mode="before")
    @classmethod
    def parse_confusion_matrix(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return None
        return v

    @field_validator("class_labels", mode="before")
    @classmethod
    def parse_class_labels(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return []
        return v


class ExperimentCreate(BaseModel):
    """Schema for creating a new evaluation experiment."""

    dataset_id: int
    name: str
    description: Optional[str] = None
    condition: str  # original | original+traditional | original+cvae | original+traditional+cvae
    classifier: str  # random_forest | svm
    cvae_run_id: Optional[int] = None
    augmentation_config: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    random_seed: int = 42


class ExperimentRead(BaseModel):
    """Schema for reading an experiment record with its evaluation results."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    name: str
    description: Optional[str] = None
    condition: str
    classifier: str
    cvae_run_id: Optional[int] = None
    augmentation_config: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    random_seed: int
    status: str
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    error_message: Optional[str] = None
    results: List[EvaluationResultRead] = []

    @field_validator("augmentation_config", mode="before")
    @classmethod
    def parse_augmentation_config(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return None
        return v

    @field_validator("hyperparameters", mode="before")
    @classmethod
    def parse_hyperparameters(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return None
        return v
