"""Experiment and EvaluationResult ORM models."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Float, ForeignKey, Boolean, JSON
from sqlalchemy.orm import relationship
from app.core.database import Base


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)

    # Configuration
    condition = Column(String(50), nullable=False)
    # Condition values:
    #   "original"            — Experiment 1
    #   "original+traditional"— Experiment 2
    #   "original+cvae"       — Experiment 3
    #   "original+traditional+cvae" — Experiment 4
    classifier = Column(String(50), nullable=False)  # random_forest | svm
    cvae_run_id = Column(Integer, ForeignKey("cvae_training_runs.id"), nullable=True)
    augmentation_config = Column(Text, nullable=True)  # JSON
    hyperparameters = Column(Text, nullable=True)  # JSON
    random_seed = Column(Integer, default=42)

    status = Column(String(50), default="pending")  # pending | running | done | failed
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    error_message = Column(Text, nullable=True)

    # Relationships
    dataset = relationship("Dataset", back_populates="experiments")
    results = relationship(
        "EvaluationResult", back_populates="experiment", cascade="all, delete-orphan"
    )


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False, index=True)

    # Overall metrics
    accuracy = Column(Float, nullable=True)
    precision_macro = Column(Float, nullable=True)
    recall_macro = Column(Float, nullable=True)
    f1_macro = Column(Float, nullable=True)

    # Sample counts
    train_samples = Column(Integer, nullable=True)
    test_samples = Column(Integer, nullable=True)

    # Detailed results (JSON)
    per_class_metrics = Column(Text, nullable=True)  # JSON
    confusion_matrix = Column(Text, nullable=True)   # JSON
    class_labels = Column(Text, nullable=True)       # JSON list

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    experiment = relationship("Experiment", back_populates="results")

