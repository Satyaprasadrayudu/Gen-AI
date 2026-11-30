"""CVAERun and GeneratedSequence ORM models."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Float, ForeignKey, Boolean, JSON
from sqlalchemy.orm import relationship
from app.core.database import Base


class CVAERun(Base):
    __tablename__ = "cvae_training_runs"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    status = Column(String(50), default="pending")  # pending | running | done | failed | stopped

    # Hyperparameters
    latent_dim = Column(Integer, default=64)
    sequence_length = Column(Integer, default=30)
    epochs = Column(Integer, default=50)
    batch_size = Column(Integer, default=32)
    learning_rate = Column(Float, default=0.001)
    beta = Column(Float, default=1.0)
    random_seed = Column(Integer, default=42)

    # Architecture
    hidden_dim = Column(Integer, default=256)
    num_classes = Column(Integer, default=4)

    # Training results
    best_val_loss = Column(Float, nullable=True)
    final_train_loss = Column(Float, nullable=True)
    final_val_loss = Column(Float, nullable=True)
    training_history = Column(Text, nullable=True)  # JSON list of epoch losses

    # Checkpoint
    checkpoint_path = Column(String(1024), nullable=True)

    # Timing
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    error_message = Column(Text, nullable=True)

    # Relationships
    dataset = relationship("Dataset", back_populates="cvae_runs")
    generated_sequences = relationship(
        "GeneratedSequence", back_populates="cvae_run", cascade="all, delete-orphan"
    )


class GeneratedSequence(Base):
    __tablename__ = "generated_sequences"

    id = Column(Integer, primary_key=True, index=True)
    cvae_run_id = Column(Integer, ForeignKey("cvae_training_runs.id"), nullable=False, index=True)
    activity_label = Column(String(100), nullable=True)
    count = Column(Integer, default=1)
    sequence_length = Column(Integer, nullable=False)
    latent_dim = Column(Integer, nullable=False)
    random_seed = Column(Integer, nullable=True)
    npz_path = Column(String(1024), nullable=True)
    csv_path = Column(String(1024), nullable=True)
    validation_passed = Column(Boolean, nullable=True)
    validation_notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    cvae_run = relationship("CVAERun", back_populates="generated_sequences")

