from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Auto Manga Panel Creator API"
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    manga_style_lora_path: str | None = None
    controlnet_canny_model_id: str = "diffusers/controlnet-canny-sdxl-1.0"
    controlnet_openpose_model_id: str = "thibaud/controlnet-openpose-sdxl-1.0"
    controlnet_depth_model_id: str = "diffusers/controlnet-depth-sdxl-1.0"

    use_float16: bool = True
    enable_model_cpu_offload: bool = True
    enable_xformers: bool = False
    enable_attention_slicing: bool = True

    output_root: Path = Path("storage")
    character_image_dir: Path = Path("storage/characters")
    output_image_dir: Path = Path("storage/outputs")
    lora_dir: Path = Path("storage/lora/characters")
    database_url: str = "sqlite:///./storage/characters.db"

    train_steps: int = 800
    train_learning_rate: float = 1e-4
    train_batch_size: int = 1
    train_resolution: int = 1024

    frontend_origin: str = "http://localhost:3000"
    redis_url: str = "redis://localhost:6379/0"
    training_queue_name: str = "training"
    base_prompt_prefix: str = "manga panel, black and white, high contrast, detailed lineart"
    default_guidance_scale: float = 7.5
    default_num_inference_steps: int = 20
    default_num_images: int = 1
    fast_mode_steps: int = 20
    fast_mode_num_images: int = 1
    quality_mode_steps: int = 35
    quality_mode_num_images: int = 2


settings = Settings()
