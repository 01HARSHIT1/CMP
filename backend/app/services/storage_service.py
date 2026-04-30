import re
import shutil
from pathlib import Path
from uuid import uuid4

from PIL import Image

from app.config import settings


def ensure_storage_dirs() -> None:
    settings.output_root.mkdir(parents=True, exist_ok=True)
    settings.character_image_dir.mkdir(parents=True, exist_ok=True)
    settings.output_image_dir.mkdir(parents=True, exist_ok=True)
    settings.lora_dir.mkdir(parents=True, exist_ok=True)


def slugify_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-")


def character_folder(character_name: str) -> Path:
    folder = settings.character_image_dir / slugify_name(character_name)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def character_best_folder(character_name: str) -> Path:
    folder = character_folder(character_name) / "best"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_images(images: list[Image.Image], output_dir: Path, prefix: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, image in enumerate(images):
        file_path = output_dir / f"{prefix}_{idx}_{uuid4().hex[:8]}.png"
        image.save(file_path)
        paths.append(file_path)
    return paths


def copy_files_to_dir(paths: list[str], output_dir: Path, prefix: str = "best") -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for idx, path in enumerate(paths):
        src = Path(path)
        if not src.exists():
            continue
        target = output_dir / f"{prefix}_{idx}_{uuid4().hex[:8]}{src.suffix or '.png'}"
        shutil.copy2(src, target)
        copied.append(target)
    return copied


def to_public_url(path: str | Path) -> str:
    resolved = Path(path).as_posix()
    storage_prefix = settings.output_root.as_posix().strip("/")
    if f"/{storage_prefix}/" in f"/{resolved}":
        rel = resolved.split(f"{storage_prefix}/", 1)[1]
        return f"/storage/{rel}"
    if resolved.startswith(storage_prefix + "/"):
        rel = resolved[len(storage_prefix) + 1 :]
        return f"/storage/{rel}"
    return f"/storage/{resolved}"
