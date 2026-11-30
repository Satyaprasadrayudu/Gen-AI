"""Video ORM model."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Float, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from app.core.database import Base


class Video(Base):
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    filename = Column(String(512), nullable=False)
    original_filename = Column(String(512), nullable=False)
    file_path = Column(String(1024), nullable=False)
    file_size_bytes = Column(Integer, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    fps = Column(Float, nullable=True)
    frame_count = Column(Integer, nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    activity_label = Column(String(100), nullable=True)
    athlete_id = Column(String(100), nullable=True)
    session_id = Column(String(100), nullable=True)
    split = Column(String(20), nullable=True)  # train / val / test
    pose_extracted = Column(Boolean, default=False)
    pose_extraction_id = Column(Integer, nullable=True)
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    dataset = relationship("Dataset", back_populates="videos")
    pose_extraction = relationship(
        "PoseExtraction", back_populates="video", uselist=False, cascade="all, delete-orphan"
    )

