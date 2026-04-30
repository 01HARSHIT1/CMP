import re
from pathlib import Path

from rapidfuzz import fuzz
from sqlalchemy.orm import Session

from app.models import Character
from app.services.storage_service import slugify_name


def character_token(name: str) -> str:
    return f"<{slugify_name(name)}>"


def find_character_by_name(db: Session, name: str) -> Character | None:
    cleaned = name.strip().lower()
    if not cleaned:
        return None
    for character in db.query(Character).all():
        names = [character.character_name.lower(), *(item.lower() for item in (character.aliases or []))]
        if cleaned in names:
            return character
    return _fuzzy_find(db, cleaned)


def find_character_in_prompt(db: Session, prompt: str) -> Character | None:
    candidates = db.query(Character).all()
    lower_prompt = prompt.lower()
    for character in candidates:
        all_names = [character.character_name, *(character.aliases or [])]
        for name in all_names:
            pattern = rf"\b{re.escape(name.lower())}\b"
            if re.search(pattern, lower_prompt):
                return character
    return _fuzzy_find(db, lower_prompt)


def _fuzzy_find(db: Session, lookup_text: str) -> Character | None:
    best_score = 0
    best_char = None
    for character in db.query(Character).all():
        names = [character.character_name, *(character.aliases or [])]
        for candidate in names:
            score = max(
                fuzz.ratio(lookup_text.lower(), candidate.lower()),
                fuzz.partial_ratio(lookup_text.lower(), candidate.lower()),
            )
            if score > best_score:
                best_score = score
                best_char = character
    if best_score >= 85:
        return best_char
    return None


def prompt_with_token(prompt: str, token: str) -> str:
    if token in prompt:
        return prompt
    return f"{token}, {prompt}"


def update_character_lora_path(db: Session, character: Character, lora_dir: Path) -> Character:
    safetensor_file = lora_dir / "pytorch_lora_weights.safetensors"
    if safetensor_file.exists():
        character.lora_path = str(safetensor_file)
        db.add(character)
        db.commit()
        db.refresh(character)
    return character


def set_character_best_images(db: Session, character: Character, image_paths: list[str]) -> Character:
    character.best_image_paths = image_paths
    db.add(character)
    db.commit()
    db.refresh(character)
    return character
