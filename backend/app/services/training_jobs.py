import subprocess
import sys
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.models import Character, TrainingJobRecord


def _session_factory(db_url: str):
    engine = create_engine(
        db_url,
        connect_args={"check_same_thread": False} if db_url.startswith("sqlite") else {},
    )
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _append_log(record: TrainingJobRecord, message: str) -> None:
    current = (record.logs or "").rstrip()
    if current:
        record.logs = f"{current}\n{message}"
    else:
        record.logs = message


def run_character_training_job(
    db_url: str,
    job_id: str,
    character_name: str,
    token: str,
    image_dir: str,
    output_dir: str,
) -> None:
    session_factory = _session_factory(db_url)
    db: Session = session_factory()
    record = db.query(TrainingJobRecord).filter(TrainingJobRecord.job_id == job_id).first()
    if not record:
        db.close()
        return
    try:
        record.status = "running"
        record.progress = 5
        record.started_at = datetime.utcnow()
        _append_log(record, "Training started.")
        db.add(record)
        db.commit()

        script_path = Path("training/train_character_lora.py")
        command = [
            sys.executable,
            str(script_path),
            "--pretrained_model",
            settings.base_model_id,
            "--instance_data_dir",
            str(image_dir),
            "--output_dir",
            str(output_dir),
            "--instance_prompt",
            f"{token} manga character",
            "--resolution",
            str(settings.train_resolution),
            "--train_batch_size",
            str(settings.train_batch_size),
            "--max_train_steps",
            str(settings.train_steps),
            "--learning_rate",
            str(settings.train_learning_rate),
        ]

        process = subprocess.run(command, capture_output=True, text=True)
        record.progress = 85
        _append_log(record, process.stdout.strip()[-2000:] if process.stdout else "")
        if process.returncode != 0:
            record.status = "failed"
            record.error = process.stderr[-2000:] if process.stderr else "Training process failed."
            _append_log(record, f"Training failed: {record.error}")
        else:
            safetensor_file = Path(output_dir) / "pytorch_lora_weights.safetensors"
            record.progress = 100
            record.status = "completed"
            _append_log(record, "Training completed successfully.")
            character = db.query(Character).filter(Character.character_name == character_name).first()
            if character and safetensor_file.exists():
                character.lora_path = str(safetensor_file)
                db.add(character)
    except Exception as exc:
        record.status = "failed"
        record.error = str(exc)
        _append_log(record, f"Unhandled training error: {exc}")
    finally:
        record.finished_at = datetime.utcnow()
        if record.status == "running":
            record.status = "failed"
            record.error = "Job exited unexpectedly."
            _append_log(record, "Job exited unexpectedly.")
        db.add(record)
        db.commit()
        db.close()
