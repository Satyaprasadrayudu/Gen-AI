"""PoseExtraction ORM model."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Float, ForeignKey, Boolean, JSON
from sqlalchemy.orm import relationship
from app.core.database import Base


class PoseExtraction(Base):
    __tablename__ = "pose_extractions"

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, unique=True, index=True)
    status = Column(String(50), default="pending")  # pending | running | done | failed
    total_frames = Column(Integer, nullable=True)
    valid_frames = Column(Integer, nullable=True)
    detection_rate = Column(Float, nullable=True)  # fraction of frames with pose detected
    landmark_count = Column(Integer, nullable=True)  # 33 for MediaPipe Pose
    output_csv_path = Column(String(1024), nullable=True)
    output_json_path = Column(String(1024), nullable=True)
    output_npz_path = Column(String(1024), nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    video = relationship("Video", back_populates="pose_extraction")

