from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, JSON, String, Text

from app.database import Base


class Character(Base):
    __tablename__ = "characters"

    id = Column(Integer, primary_key=True, index=True)
    character_name = Column(String(120), unique=True, nullable=False, index=True)
    token = Column(String(140), unique=True, nullable=False)
    image_paths = Column(JSON, nullable=False, default=list)
    best_image_paths = Column(JSON, nullable=False, default=list)
    aliases = Column(JSON, nullable=False, default=list)
    lora_path = Column(String(500), nullable=True)
    embedding_vector = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TrainingJobRecord(Base):
    __tablename__ = "training_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(64), unique=True, nullable=False, index=True)
    character_name = Column(String(120), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="pending")
    progress = Column(Integer, nullable=False, default=0)
    logs = Column(Text, nullable=True)
    output_dir = Column(String(500), nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
