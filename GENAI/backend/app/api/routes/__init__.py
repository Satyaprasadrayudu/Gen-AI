"""Expose all API routers."""
from app.api.routes import (
    datasets,
    videos,
    pose,
    motion,
    cvae,
    augmentation,
    evaluation,
    experiments,
    assistant,
    jobs,
)

__all__ = [
    "datasets",
    "videos",
    "pose",
    "motion",
    "cvae",
    "augmentation",
    "evaluation",
    "experiments",
    "assistant",
    "jobs",
]
