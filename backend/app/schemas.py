from typing import Literal

from pydantic import BaseModel, Field


class CreateCharacterRequest(BaseModel):
    character_name: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=3)
    negative_prompt: str = ""
    seed: int | None = None
    selected_indices: list[int] | None = None
    aliases: list[str] | None = None


class GenerateWithCharacterRequest(BaseModel):
    prompt: str = Field(min_length=3)
    character_name: str | None = None
    negative_prompt: str = ""
    seed: int | None = None
    mode: Literal["fast", "quality", "custom"] | None = "fast"
    num_images: int | None = Field(default=None, ge=1, le=8)
    guidance_scale: float | None = Field(default=None, ge=1.0, le=20.0)
    num_inference_steps: int | None = Field(default=None, ge=5, le=80)
    lora_scale: float = Field(default=1.0, ge=0.1, le=1.5)


class MarkBestImagesRequest(BaseModel):
    image_paths: list[str] = Field(default_factory=list)


class UpdateAliasesRequest(BaseModel):
    aliases: list[str] = Field(default_factory=list)


class CharacterResponse(BaseModel):
    id: int
    character_name: str
    token: str
    image_urls: list[str]
    lora_path: str | None

    class Config:
        from_attributes = True
