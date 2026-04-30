from datetime import datetime
from pathlib import Path
from uuid import uuid4

from rq.job import Job
from rq.job import JobStatus
from rq.registry import (
    DeferredJobRegistry,
    FailedJobRegistry,
    FinishedJobRegistry,
    ScheduledJobRegistry,
    StartedJobRegistry,
)
from rq.exceptions import NoSuchJobError
from sqlalchemy.orm import Session

from app.config import settings
from app.logging_utils import get_logger, structured_log
from app.models import TrainingJobRecord
from app.services.queue_service import get_training_queue
from app.services.storage_service import slugify_name
from app.services.training_jobs import run_character_training_job

logger = get_logger(__name__)


def _drop_job_from_redis(queue, job_id: str) -> None:
    try:
        job = Job.fetch(job_id, connection=queue.connection)
        try:
            job.cancel()
        except Exception:
            pass
        try:
            job.delete()
        except Exception:
            pass
    except Exception:
        pass

    registries = (
        FailedJobRegistry(queue.name, connection=queue.connection),
        StartedJobRegistry(queue.name, connection=queue.connection),
        FinishedJobRegistry(queue.name, connection=queue.connection),
        DeferredJobRegistry(queue.name, connection=queue.connection),
        ScheduledJobRegistry(queue.name, connection=queue.connection),
    )
    for registry in registries:
        try:
            if job_id in registry.get_job_ids():
                registry.remove(job_id, delete_job=True)
        except Exception:
            continue


def _cleanup_old_character_jobs(db: Session, queue, character_name: str) -> None:
    # Keep only completed history; stale/failed/pending/running are auto-pruned
    # so that the newest request is always the only active candidate.
    existing = (
        db.query(TrainingJobRecord)
        .filter(TrainingJobRecord.character_name == character_name)
        .order_by(TrainingJobRecord.created_at.desc())
        .all()
    )
    for record in existing:
        if record.status == "completed":
            continue
        _drop_job_from_redis(queue, record.job_id)
        # Remove noisy failed/pending/running/cancelled records to keep UI clean.
        db.delete(record)
    db.commit()


def _sync_record_with_rq_status(db: Session, record: TrainingJobRecord, queue) -> TrainingJobRecord:
    try:
        rq_job = Job.fetch(record.job_id, connection=queue.connection)
        status = rq_job.get_status(refresh=True)

        if status == JobStatus.QUEUED:
            if record.status not in {"pending", "running"}:
                record.status = "pending"
            record.progress = min(record.progress, 5)
        elif status == JobStatus.STARTED:
            if record.status != "running":
                record.status = "running"
                if not record.started_at:
                    record.started_at = datetime.utcnow()
            record.progress = max(record.progress, 5)
        elif status == JobStatus.FINISHED:
            if record.status != "completed":
                record.status = "completed"
                record.progress = 100
                record.finished_at = record.finished_at or datetime.utcnow()
        elif status == JobStatus.FAILED:
            if record.status != "failed":
                record.status = "failed"
                record.finished_at = record.finished_at or datetime.utcnow()
            exc = (rq_job.exc_info or "").strip()
            if exc:
                record.error = exc[-2000:]

        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except NoSuchJobError:
        # If Redis no longer has the job but DB says pending/running, mark failed
        # so stale queue rows do not block future training visibility.
        if record.status in {"pending", "running"}:
            record.status = "failed"
            record.finished_at = datetime.utcnow()
            msg = "Job was removed from queue before completion (abandoned or cleaned up)."
            record.error = msg
            current = (record.logs or "").strip()
            record.logs = f"{current}\n{msg}" if current else msg
            db.add(record)
            db.commit()
            db.refresh(record)
        return record


def enqueue_character_training(db: Session, character_name: str, token: str, image_dir: Path) -> TrainingJobRecord:
    output_dir = settings.lora_dir / f"{slugify_name(character_name)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid4().hex

    queue = get_training_queue()
    _cleanup_old_character_jobs(db, queue, character_name)

    record = TrainingJobRecord(
        job_id=job_id,
        character_name=character_name,
        status="pending",
        progress=0,
        logs="Queued for training.",
        output_dir=str(output_dir),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    try:
        queue.enqueue(
            run_character_training_job,
            settings.database_url,
            record.job_id,
            character_name,
            token,
            str(image_dir),
            str(output_dir),
            job_id=record.job_id,
        )
    except Exception as exc:
        record.status = "failed"
        record.error = f"Queue unavailable: {exc}"
        record.logs = f"{record.logs}\nQueue unavailable. Start Redis + worker to enable training."
        db.add(record)
        db.commit()
        db.refresh(record)
    structured_log(
        logger,
        "training.enqueued",
        job_id=record.job_id,
        character_name=character_name,
        image_dir=str(image_dir),
        output_dir=str(output_dir),
        queue=settings.training_queue_name,
    )
    return record


def get_training_job_record(db: Session, job_id: str) -> TrainingJobRecord | None:
    record = db.query(TrainingJobRecord).filter(TrainingJobRecord.job_id == job_id).first()
    if not record:
        return None

    queue = get_training_queue()
    try:
        record = _sync_record_with_rq_status(db, record, queue)
    except Exception:
        # If the queue is unavailable, return persisted DB status.
        pass
    return record
