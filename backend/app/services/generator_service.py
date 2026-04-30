import random
import threading
import time
from pathlib import Path
from typing import Literal

import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionXLControlNetPipeline,
    StableDiffusionXLPipeline,
)
from PIL import Image

from app.config import settings
from app.logging_utils import get_logger, structured_log
from app.services.prompt_service import wrap_user_prompt


logger = get_logger(__name__)


class PipelineManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        self._base_pipeline: StableDiffusionXLPipeline | None = None
        self._cpu_base_pipeline: StableDiffusionXLPipeline | None = None
        self._control_pipelines: dict[str, StableDiffusionXLControlNetPipeline] = {}
        self._cpu_control_pipelines: dict[str, StableDiffusionXLControlNetPipeline] = {}
        structured_log(
            logger,
            "device.selected",
            device=self._resolved_device,
            cuda_available=torch.cuda.is_available(),
            gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )

    @property
    def device(self) -> str:
        return self._resolved_device

    @staticmethod
    def _dtype_for_device(target_device: str) -> torch.dtype:
        if target_device == "cuda" and settings.use_float16:
            return torch.float16
        return torch.float32

    @staticmethod
    def _variant_for_dtype(dtype: torch.dtype) -> str | None:
        return "fp16" if dtype == torch.float16 else None

    @property
    def vram_mode(self) -> str:
        return "fp16" if self._dtype_for_device(self.device) == torch.float16 else "fp32"

    def _optimize_pipeline(self, pipe):
        # Explicitly place model on the selected device, then apply memory optimizations.
        pipe.to(self.device)
        if self.device == "cuda":
            if settings.enable_attention_slicing:
                pipe.enable_attention_slicing("auto")
            if settings.enable_model_cpu_offload:
                pipe.enable_model_cpu_offload()
            if settings.enable_xformers:
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception as exc:
                    structured_log(logger, "xformers.unavailable", error=str(exc))
        return pipe

    @staticmethod
    def _seed_generators(num_images: int, seed: int | None, device: str) -> list[torch.Generator]:
        start_seed = seed if seed is not None else random.randint(0, 2_147_483_647)
        return [torch.Generator(device=device).manual_seed(start_seed + idx) for idx in range(num_images)]

    def _load_base_on_device(self, target_device: str) -> StableDiffusionXLPipeline:
        with self._lock:
            if target_device == "cuda" and self._base_pipeline is not None:
                return self._base_pipeline
            if target_device == "cpu" and self._cpu_base_pipeline is not None:
                return self._cpu_base_pipeline

            dtype = self._dtype_for_device(target_device)
            variant = self._variant_for_dtype(dtype)
            try:
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    settings.base_model_id,
                    torch_dtype=dtype,
                    use_safetensors=True,
                    variant=variant,
                )
                if settings.manga_style_lora_path and Path(settings.manga_style_lora_path).exists():
                    pipe.load_lora_weights(settings.manga_style_lora_path, adapter_name="manga-style")
                    pipe.set_adapters(["manga-style"], adapter_weights=[0.9])

                if target_device == "cuda":
                    self._base_pipeline = self._optimize_pipeline(pipe)
                    return self._base_pipeline

                pipe.to("cpu")
                if settings.enable_attention_slicing:
                    pipe.enable_attention_slicing("auto")
                self._cpu_base_pipeline = pipe
                return self._cpu_base_pipeline
            except Exception as exc:
                structured_log(logger, "model.load_failed", model=settings.base_model_id, error=str(exc))
                raise RuntimeError(f"Failed to load SDXL base model: {exc}") from exc

    def load_base(self) -> StableDiffusionXLPipeline:
        return self._load_base_on_device(self.device)

    def _resolve_control_model(self, mode: str) -> str:
        if mode == "canny":
            return settings.controlnet_canny_model_id
        if mode == "openpose":
            return settings.controlnet_openpose_model_id
        if mode == "depth":
            return settings.controlnet_depth_model_id
        raise ValueError(f"Unsupported control mode: {mode}")

    def _load_control_on_device(self, mode: str, target_device: str) -> StableDiffusionXLControlNetPipeline:
        mode = mode.lower()
        with self._lock:
            cache = self._control_pipelines if target_device == "cuda" else self._cpu_control_pipelines
            if mode in cache:
                return cache[mode]

            model_id = self._resolve_control_model(mode)
            dtype = self._dtype_for_device(target_device)
            variant = self._variant_for_dtype(dtype)
            try:
                controlnet = ControlNetModel.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    use_safetensors=True,
                    variant=variant,
                )
                pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                    settings.base_model_id,
                    controlnet=controlnet,
                    torch_dtype=dtype,
                    use_safetensors=True,
                    variant=variant,
                )

                if target_device == "cuda":
                    cache[mode] = self._optimize_pipeline(pipe)
                else:
                    pipe.to("cpu")
                    if settings.enable_attention_slicing:
                        pipe.enable_attention_slicing("auto")
                    cache[mode] = pipe
                return cache[mode]
            except Exception as exc:
                structured_log(logger, "model.load_failed", model=model_id, error=str(exc))
                raise RuntimeError(f"Failed to load ControlNet model for mode '{mode}': {exc}") from exc

    def load_control(self, mode: str) -> StableDiffusionXLControlNetPipeline:
        return self._load_control_on_device(mode, self.device)

    @staticmethod
    def _apply_character_lora(pipe, lora_path: str | None, scale: float):
        pipe.unload_lora_weights()
        if lora_path:
            pipe.load_lora_weights(lora_path, adapter_name="character")
            pipe.set_adapters(["character"], adapter_weights=[scale])

    @staticmethod
    def _resolve_mode_defaults(
        mode: Literal["fast", "quality"] | str | None,
        num_images: int | None,
        num_inference_steps: int | None,
    ) -> tuple[int, int, str]:
        mode_value = (mode or "fast").lower()
        if mode_value not in {"fast", "quality"}:
            mode_value = "fast"

        default_images = settings.fast_mode_num_images if mode_value == "fast" else settings.quality_mode_num_images
        default_steps = settings.fast_mode_steps if mode_value == "fast" else settings.quality_mode_steps

        resolved_images = num_images if num_images is not None else default_images
        resolved_steps = num_inference_steps if num_inference_steps is not None else default_steps
        return resolved_images, resolved_steps, mode_value

    @staticmethod
    def _run_single_generation(
        pipe,
        prompt: str,
        negative_prompt: str,
        generator: torch.Generator,
        guidance_scale: float,
        num_inference_steps: int,
        control_image: Image.Image | None = None,
        conditioning_scale: float | None = None,
    ) -> Image.Image:
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_images_per_prompt": 1,
            "generator": generator,
            "guidance_scale": guidance_scale,
            "num_inference_steps": num_inference_steps,
        }
        if control_image is not None:
            kwargs["image"] = control_image
            kwargs["controlnet_conditioning_scale"] = conditioning_scale if conditioning_scale is not None else 0.75
        return pipe(**kwargs).images[0]

    @staticmethod
    def _is_cuda_oom(exc: Exception) -> bool:
        return "out of memory" in str(exc).lower()

    def _generate_sequential(
        self,
        *,
        pipe,
        prompt: str,
        negative_prompt: str,
        num_images: int,
        seed: int | None,
        guidance_scale: float,
        num_inference_steps: int,
        control_image: Image.Image | None = None,
        conditioning_scale: float | None = None,
        allow_cpu_retry: bool = True,
        on_retry_cpu=None,
    ) -> tuple[list[Image.Image], str]:
        run_device = self.device
        generators = self._seed_generators(num_images, seed, device=run_device)
        try:
            images = []
            for idx in range(num_images):
                images.append(
                    self._run_single_generation(
                        pipe=pipe,
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        generator=generators[idx],
                        guidance_scale=guidance_scale,
                        num_inference_steps=num_inference_steps,
                        control_image=control_image,
                        conditioning_scale=conditioning_scale,
                    )
                )
            return images, run_device
        except RuntimeError as exc:
            if run_device == "cuda" and allow_cpu_retry and self._is_cuda_oom(exc):
                structured_log(logger, "generation.cuda_oom_fallback", error=str(exc))
                torch.cuda.empty_cache()
                if on_retry_cpu is None:
                    raise

                cpu_pipe = on_retry_cpu()
                cpu_generators = self._seed_generators(num_images, seed, device="cpu")
                images = []
                for idx in range(num_images):
                    images.append(
                        self._run_single_generation(
                            pipe=cpu_pipe,
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            generator=cpu_generators[idx],
                            guidance_scale=guidance_scale,
                            num_inference_steps=num_inference_steps,
                            control_image=control_image,
                            conditioning_scale=conditioning_scale,
                        )
                    )
                return images, "cpu-fallback"
            raise

    def get_device_info(self) -> dict:
        cuda_available = torch.cuda.is_available()
        info = {
            "cuda_available": cuda_available,
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        }
        if cuda_available:
            free_mem, total_mem = torch.cuda.mem_get_info()
            info["vram_info"] = {
                "free_gb": round(free_mem / (1024**3), 2),
                "total_gb": round(total_mem / (1024**3), 2),
            }
        return info

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int | None = None,
        seed: int | None = None,
        guidance_scale: float | None = None,
        num_inference_steps: int | None = None,
        character_lora_path: str | None = None,
        lora_scale: float = 1.0,
        character_name: str | None = None,
        mode: Literal["fast", "quality"] | str | None = "fast",
    ) -> tuple[list[Image.Image], dict]:
        final_images, final_steps, final_mode = self._resolve_mode_defaults(mode, num_images, num_inference_steps)
        final_guidance = settings.default_guidance_scale if guidance_scale is None else guidance_scale
        final_prompt = wrap_user_prompt(prompt)

        pipe = self.load_base()
        self._apply_character_lora(pipe, character_lora_path, lora_scale)
        started = time.perf_counter()
        images, run_device = self._generate_sequential(
            pipe=pipe,
            prompt=final_prompt,
            negative_prompt=negative_prompt,
            num_images=final_images,
            seed=seed,
            guidance_scale=final_guidance,
            num_inference_steps=final_steps,
            on_retry_cpu=lambda: self._load_base_on_device("cpu"),
        )
        duration = time.perf_counter() - started

        vram_mode = self.vram_mode if run_device == "cuda" else "fp32"
        structured_log(
            logger,
            "generation.completed",
            prompt=final_prompt,
            character_name=character_name,
            seed=seed,
            num_images=final_images,
            num_inference_steps=final_steps,
            mode=final_mode,
            device=run_device,
            vram_mode=vram_mode,
            model_used=settings.base_model_id,
            generation_time=round(duration, 4),
            lora_applied=bool(character_lora_path),
        )
        return images, {
            "generation_time": duration,
            "model_used": settings.base_model_id,
            "lora_applied": bool(character_lora_path),
            "device_used": run_device,
            "vram_mode": vram_mode,
            "mode": final_mode,
            "num_images": final_images,
            "num_inference_steps": final_steps,
        }

    def generate_with_controlnet(
        self,
        prompt: str,
        control_image: Image.Image,
        mode: str,
        negative_prompt: str = "",
        num_images: int | None = None,
        seed: int | None = None,
        guidance_scale: float | None = None,
        num_inference_steps: int | None = None,
        conditioning_scale: float = 0.75,
        character_lora_path: str | None = None,
        lora_scale: float = 1.0,
        character_name: str | None = None,
        generation_mode: Literal["fast", "quality"] | str | None = "fast",
    ) -> tuple[list[Image.Image], dict]:
        final_images, final_steps, final_mode = self._resolve_mode_defaults(
            generation_mode, num_images, num_inference_steps
        )
        final_guidance = settings.default_guidance_scale if guidance_scale is None else guidance_scale
        final_prompt = wrap_user_prompt(prompt)

        pipe = self.load_control(mode)
        self._apply_character_lora(pipe, character_lora_path, lora_scale)
        started = time.perf_counter()
        images, run_device = self._generate_sequential(
            pipe=pipe,
            prompt=final_prompt,
            negative_prompt=negative_prompt,
            num_images=final_images,
            seed=seed,
            guidance_scale=final_guidance,
            num_inference_steps=final_steps,
            control_image=control_image,
            conditioning_scale=conditioning_scale,
            on_retry_cpu=lambda: self._load_control_on_device(mode, "cpu"),
        )
        duration = time.perf_counter() - started

        vram_mode = self.vram_mode if run_device == "cuda" else "fp32"
        structured_log(
            logger,
            "generation.controlnet_completed",
            prompt=final_prompt,
            character_name=character_name,
            seed=seed,
            num_images=final_images,
            num_inference_steps=final_steps,
            mode=final_mode,
            control_mode=mode,
            strictness=conditioning_scale,
            device=run_device,
            vram_mode=vram_mode,
            model_used=f"{settings.base_model_id} + {mode}",
            generation_time=round(duration, 4),
            lora_applied=bool(character_lora_path),
        )
        return images, {
            "generation_time": duration,
            "model_used": f"{settings.base_model_id} + {mode}",
            "lora_applied": bool(character_lora_path),
            "device_used": run_device,
            "vram_mode": vram_mode,
            "mode": final_mode,
            "num_images": final_images,
            "num_inference_steps": final_steps,
        }


pipeline_manager = PipelineManager()
