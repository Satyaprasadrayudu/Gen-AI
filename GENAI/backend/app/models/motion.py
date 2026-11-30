"""MotionSequence ORM model (prepared sequences ready for CVAE)."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Float, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from app.core.database import Base


class MotionSequence(Base):
    __tablename__ = "motion_sequences"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=True, index=True)
    activity_label = Column(String(100), nullable=True)
    athlete_id = Column(String(100), nullable=True)
    session_id = Column(String(100), nullable=True)
    split = Column(String(20), nullable=True)  # train | val | test
    sequence_length = Column(Integer, nullable=False)
    landmark_count = Column(Integer, nullable=False)
    features_per_landmark = Column(Integer, default=3)  # x, y, z
    npz_path = Column(String(1024), nullable=True)
    is_synthetic = Column(Boolean, default=False)
    source = Column(String(50), default="real")  # real | cvae | augmented
    created_at = Column(DateTime, default=datetime.utcnow)

