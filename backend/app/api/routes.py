from io import BytesIO
from pathlib import Path
from time import perf_counter

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.errors import generation_error, model_load_error, training_error
from app.logging_utils import get_logger, structured_log
from app.models import Character
from app.schemas import (
    CreateCharacterRequest,
    GenerateWithCharacterRequest,
    MarkBestImagesRequest,
    UpdateAliasesRequest,
)
from app.services.character_service import (
    character_token,
    find_character_by_name,
    find_character_in_prompt,
    prompt_with_token,
    set_character_best_images,
    update_character_lora_path,
)
from app.services.generator_service import pipeline_manager
from app.services.preprocess_service import ControlImageProcessor
from app.services.storage_service import (
    character_best_folder,
    character_folder,
    copy_files_to_dir,
    save_images,
    to_public_url,
)
from app.services.training_service import enqueue_character_training, get_training_job_record


router = APIRouter()
control_processor = ControlImageProcessor()
logger = get_logger(__name__)


def resolve_generation_controls(
    mode: str | None,
    user_steps: int | None,
    user_num_images: int | None,
    user_guidance: float | None,
) -> tuple[str, int, int, float]:
    selected_mode = (mode or "fast").lower()

    if selected_mode == "fast":
        steps = 20
        num_images = 1
        guidance = 6.5
    elif selected_mode == "quality":
        steps = 35
        num_images = 2
        guidance = 7.5
    elif selected_mode == "custom":
        steps = user_steps if user_steps is not None else settings.default_num_inference_steps
        num_images = user_num_images if user_num_images is not None else 1
        guidance = user_guidance if user_guidance is not None else settings.default_guidance_scale
    else:
        selected_mode = "fast"
        steps = settings.default_num_inference_steps
        num_images = 1
        guidance = settings.default_guidance_scale

    # Hard limits for low VRAM safety.
    steps = min(steps, 40)
    num_images = min(num_images, 2)
    guidance = max(1.0, min(guidance, 10.0))
    return selected_mode, steps, num_images, guidance


@router.get("/health")
def health_check():
    return {"status": "ok"}


@router.get("/debug/device")
def debug_device():
    return pipeline_manager.get_device_info()


@router.get("/characters")
def list_characters(db: Session = Depends(get_db)):
    characters = db.query(Character).order_by(Character.created_at.desc()).all()
    result = []
    for item in characters:
        result.append(
            {
                "id": item.id,
                "character_name": item.character_name,
                "token": item.token,
                "lora_path": item.lora_path,
                "image_urls": [to_public_url(path) for path in item.image_paths or []],
                "best_image_urls": [to_public_url(path) for path in item.best_image_paths or []],
                "aliases": item.aliases or [],
            }
        )
    return result


@router.post("/characters/{character_name}/best-images")
def mark_best_images(character_name: str, payload: MarkBestImagesRequest, db: Session = Depends(get_db)):
    character = find_character_by_name(db, character_name)
    if not character:
        raise HTTPException(status_code=404, detail="Character not found.")
    copied_paths = copy_files_to_dir(payload.image_paths, character_best_folder(character.character_name))
    if not copied_paths:
        raise HTTPException(status_code=400, detail="No valid image paths were provided.")
    updated = set_character_best_images(db, character, [str(path) for path in copied_paths])
    return {
        "character_name": updated.character_name,
        "best_image_urls": [to_public_url(path) for path in updated.best_image_paths or []],
    }


@router.post("/characters/{character_name}/aliases")
def update_aliases(character_name: str, payload: UpdateAliasesRequest, db: Session = Depends(get_db)):
    character = find_character_by_name(db, character_name)
    if not character:
        raise HTTPException(status_code=404, detail="Character not found.")
    normalized = sorted({alias.strip() for alias in payload.aliases if alias and alias.strip()})
    character.aliases = normalized
    db.add(character)
    db.commit()
    db.refresh(character)
    return {"character_name": character.character_name, "aliases": character.aliases}


@router.post("/characters/{character_name}/retrain")
def retrain_character(character_name: str, db: Session = Depends(get_db)):
    character = find_character_by_name(db, character_name)
    if not character:
        raise HTTPException(status_code=404, detail="Character not found.")
    if not character.best_image_paths:
        raise HTTPException(status_code=400, detail="No best images available for retraining.")
    try:
        training_job = enqueue_character_training(
            db=db,
            character_name=character.character_name,
            token=character.token,
            image_dir=character_best_folder(character.character_name),
        )
    except Exception as exc:
        raise training_error(str(exc)) from exc
    return {"character_name": character.character_name, "training_job_id": training_job.job_id}


@router.post("/create-character")
def create_character(payload: CreateCharacterRequest, db: Session = Depends(get_db)):
    if find_character_by_name(db, payload.character_name):
        raise HTTPException(status_code=409, detail="Character already exists.")

    token = character_token(payload.character_name)
    prompt = prompt_with_token(payload.prompt, token)
    started = perf_counter()
    try:
        images, metadata = pipeline_manager.generate(
            prompt=prompt,
            negative_prompt=payload.negative_prompt,
            num_images=4,
            seed=payload.seed,
            character_name=payload.character_name,
            mode="quality",
        )
    except RuntimeError as exc:
        if "load" in str(exc).lower():
            raise model_load_error(str(exc)) from exc
        raise generation_error(str(exc)) from exc

    chosen = payload.selected_indices or [0, 1, 2, 3]
    picked_images = [images[idx] for idx in chosen if 0 <= idx < len(images)]
    if not picked_images:
        raise HTTPException(status_code=400, detail="No valid selected indices.")

    output_dir = character_folder(payload.character_name)
    saved_paths = save_images(picked_images, output_dir, prefix="character")
    best_dir = character_best_folder(payload.character_name)
    best_paths = copy_files_to_dir([str(path) for path in saved_paths], best_dir, prefix="best")

    character = Character(
        character_name=payload.character_name.strip(),
        token=token,
        image_paths=[str(path) for path in saved_paths],
        best_image_paths=[str(path) for path in best_paths],
        aliases=payload.aliases or [],
        lora_path=None,
    )
    db.add(character)
    db.commit()
    db.refresh(character)

    try:
        training_job = enqueue_character_training(
            db=db,
            character_name=character.character_name,
            token=token,
            image_dir=best_dir if best_paths else output_dir,
        )
    except Exception as exc:
        raise training_error(str(exc)) from exc

    total_time = perf_counter() - started
    structured_log(
        logger,
        "character.create.completed",
        prompt=prompt,
        character_name=character.character_name,
        seed=payload.seed,
        num_images=4,
        generation_time=round(total_time, 4),
        device=metadata.get("device_used"),
    )

    return {
        "character_id": character.id,
        "character_name": character.character_name,
        "token": character.token,
        "image_urls": [to_public_url(path) for path in saved_paths],
        "best_image_urls": [to_public_url(path) for path in best_paths],
        "generation_time": total_time,
        "model_used": metadata.get("model_used"),
        "lora_applied": metadata.get("lora_applied"),
        "device_used": metadata.get("device_used"),
        "training_job_id": training_job.job_id,
    }


@router.get("/training-jobs/{job_id}")
def get_training_job(job_id: str, db: Session = Depends(get_db)):
    job = get_training_job_record(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    if job.status == "completed":
        character = find_character_by_name(db, job.character_name)
        if character and job.output_dir:
            update_character_lora_path(db, character, Path(job.output_dir))
    return {
        "job_id": job.job_id,
        "character_name": job.character_name,
        "status": job.status,
        "progress": job.progress,
        "logs": job.logs,
        "output_dir": job.output_dir,
        "error": job.error,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


@router.post("/generate-with-character")
def generate_with_character(payload: GenerateWithCharacterRequest, db: Session = Depends(get_db)):
    started = perf_counter()
    mode_used, final_steps, final_num_images, final_guidance = resolve_generation_controls(
        mode=payload.mode,
        user_steps=payload.num_inference_steps,
        user_num_images=payload.num_images,
        user_guidance=payload.guidance_scale,
    )
    character = None
    if payload.character_name:
        character = find_character_by_name(db, payload.character_name)
    else:
        character = find_character_in_prompt(db, payload.prompt)

    prompt = payload.prompt
    lora_path = None
    if character:
        prompt = prompt_with_token(prompt, character.token)
        lora_path = character.lora_path

    try:
        images, metadata = pipeline_manager.generate(
            prompt=prompt,
            negative_prompt=payload.negative_prompt,
            num_images=final_num_images,
            seed=payload.seed,
            guidance_scale=final_guidance,
            num_inference_steps=final_steps,
            character_lora_path=lora_path,
            lora_scale=payload.lora_scale,
            character_name=character.character_name if character else None,
            mode=mode_used,
        )
    except RuntimeError as exc:
        if "load" in str(exc).lower():
            raise model_load_error(str(exc)) from exc
        raise generation_error(str(exc)) from exc
    saved_paths = save_images(images, Path("storage/outputs"), prefix="panel")
    total_time = perf_counter() - started

    return {
        "character_name": character.character_name if character else None,
        "used_lora": bool(lora_path),
        "image_urls": [to_public_url(path) for path in saved_paths],
        "generation_time": total_time,
        "model_used": metadata.get("model_used"),
        "lora_applied": metadata.get("lora_applied"),
        "device_used": metadata.get("device_used"),
        "mode_used": mode_used,
        "final_steps": final_steps,
        "final_num_images": final_num_images,
        "final_guidance_scale": final_guidance,
    }


@router.post("/generate-with-reference")
async def generate_with_reference(
    prompt: str = Form(...),
    reference_image: UploadFile = File(...),
    character_name: str | None = Form(default=None),
    negative_prompt: str = Form(default=""),
    control_mode: str = Form(default="canny"),
    strictness: float = Form(default=0.75),
    mode: str | None = Form(default=None),
    num_images: int | None = Form(default=None),
    seed: int | None = Form(default=None),
    guidance_scale: float = Form(default=7.5),
    num_inference_steps: int | None = Form(default=None),
    lora_scale: float = Form(default=1.0),
    generation_mode: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    started = perf_counter()
    if num_images is not None and (num_images < 1 or num_images > 8):
        raise HTTPException(status_code=400, detail="num_images must be between 1 and 8.")
    if strictness < 0.0 or strictness > 1.5:
        raise HTTPException(status_code=400, detail="strictness must be between 0.0 and 1.5.")

    image_bytes = await reference_image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="reference_image is required.")
    try:
        input_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    if reference_image.content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(status_code=400, detail="Only PNG/JPEG/WEBP reference images are supported.")

    requested_mode = mode if mode is not None else generation_mode
    mode_used, final_steps, final_num_images, final_guidance = resolve_generation_controls(
        mode=requested_mode,
        user_steps=num_inference_steps,
        user_num_images=num_images,
        user_guidance=guidance_scale,
    )

    character = None
    if character_name:
        character = find_character_by_name(db, character_name)
    if not character:
        character = find_character_in_prompt(db, prompt)

    final_prompt = prompt
    lora_path = None
    if character:
        final_prompt = prompt_with_token(prompt, character.token)
        lora_path = character.lora_path

    control_image = control_processor.preprocess(input_image, control_mode)
    try:
        images, metadata = pipeline_manager.generate_with_controlnet(
            prompt=final_prompt,
            control_image=control_image,
            mode=control_mode,
            negative_prompt=negative_prompt,
            num_images=final_num_images,
            seed=seed,
            guidance_scale=final_guidance,
            num_inference_steps=final_steps,
            conditioning_scale=float(strictness),
            character_lora_path=lora_path,
            lora_scale=lora_scale,
            character_name=character.character_name if character else None,
            generation_mode=mode_used,
        )
    except RuntimeError as exc:
        if "load" in str(exc).lower():
            raise model_load_error(str(exc)) from exc
        raise generation_error(str(exc)) from exc
    saved_paths = save_images(images, Path("storage/outputs"), prefix=f"ref_{control_mode}")

    control_preview_paths = save_images([control_image], Path("storage/outputs"), prefix="control")
    total_time = perf_counter() - started
    return {
        "character_name": character.character_name if character else None,
        "control_mode": control_mode,
        "strictness": strictness,
        "control_preview_url": to_public_url(control_preview_paths[0]),
        "image_urls": [to_public_url(path) for path in saved_paths],
        "generation_time": total_time,
        "model_used": metadata.get("model_used"),
        "lora_applied": metadata.get("lora_applied"),
        "device_used": metadata.get("device_used"),
        "mode_used": mode_used,
        "final_steps": final_steps,
        "final_num_images": final_num_images,
        "final_guidance_scale": final_guidance,
    }


@router.get("/generation-history")
def generation_history(limit: int = 50):
    output_dir = Path("storage/outputs")
    files = sorted(output_dir.glob("*.png"), key=lambda item: item.stat().st_mtime, reverse=True)
    selected = files[: max(1, min(limit, 200))]
    return {"images": [to_public_url(path) for path in selected]}
