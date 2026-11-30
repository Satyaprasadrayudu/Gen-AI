"""Dataset ORM model."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Enum
from sqlalchemy.orm import relationship
from app.core.database import Base
import enum


class SportCategory(str, enum.Enum):
    football = "football"
    basketball = "basketball"
    tennis = "tennis"
    running = "running"
    gymnastics = "gymnastics"
    swimming = "swimming"
    other = "other"


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, index=True)
    description = Column(Text, nullable=True)
    sport = Column(String(100), nullable=True)
    activity_labels = Column(Text, nullable=True)  # JSON list of label strings
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    videos = relationship("Video", back_populates="dataset", cascade="all, delete-orphan")
    cvae_runs = relationship("CVAERun", back_populates="dataset", cascade="all, delete-orphan")
    experiments = relationship("Experiment", back_populates="dataset", cascade="all, delete-orphan")

