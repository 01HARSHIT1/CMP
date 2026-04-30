import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict


class CharacterDataset(Dataset):
    def __init__(self, image_dir: Path, instance_prompt: str, resolution: int):
        self.images = sorted(
            [path for path in image_dir.glob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
        )
        if not self.images:
            raise ValueError(f"No training images found in {image_dir}")
        self.instance_prompt = instance_prompt
        self.transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomResizedCrop(
                    resolution,
                    scale=(0.92, 1.0),
                    ratio=(0.98, 1.02),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(brightness=0.08, contrast=0.05),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        return {
            "pixel_values": self.transform(image),
            "prompt": self.instance_prompt,
        }


def encode_prompt(tokenizer, text_encoder, prompts, device):
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids.to(device)
    encoder_output = text_encoder(text_input_ids, output_hidden_states=True)
    prompt_embeds = encoder_output.hidden_states[-2]
    pooled_prompt_embeds = encoder_output[0]
    return prompt_embeds, pooled_prompt_embeds


def compute_time_ids(batch_size: int, resolution: int, device: torch.device):
    # SDXL expects [orig_h, orig_w, crop_y, crop_x, target_h, target_w]
    values = torch.tensor([resolution, resolution, 0, 0, resolution, resolution], device=device)
    return values.repeat(batch_size, 1)


def main():
    parser = argparse.ArgumentParser(description="Train character-specific LoRA for SDXL.")
    parser.add_argument("--pretrained_model", required=True)
    parser.add_argument("--instance_data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--instance_prompt", required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=800)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    instance_data_dir = Path(args.instance_data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_1 = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer_2")
    text_encoder_1 = CLIPTextModel.from_pretrained(args.pretrained_model, subfolder="text_encoder").to(device, dtype)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        args.pretrained_model, subfolder="text_encoder_2"
    ).to(device, dtype)
    vae = AutoencoderKL.from_pretrained(args.pretrained_model, subfolder="vae").to(device, dtype)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model, subfolder="unet").to(device, dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model, subfolder="scheduler")

    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    unet.train()

    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.learning_rate)

    dataset = CharacterDataset(instance_data_dir, args.instance_prompt, args.resolution)
    dataloader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, drop_last=True)

    steps_per_epoch = max(1, math.ceil(len(dataset) / args.train_batch_size))
    epochs = max(1, math.ceil(args.max_train_steps / steps_per_epoch))
    global_step = 0

    progress = tqdm(total=args.max_train_steps, desc="Training LoRA")
    for _ in range(epochs):
        for batch in dataloader:
            if global_step >= args.max_train_steps:
                break

            pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            with torch.no_grad():
                p1, pooled_1 = encode_prompt(tokenizer_1, text_encoder_1, list(batch["prompt"]), device)
                p2, pooled_2 = encode_prompt(tokenizer_2, text_encoder_2, list(batch["prompt"]), device)

            prompt_embeds = torch.concat([p1, p2], dim=-1).to(dtype=dtype)
            pooled_prompt_embeds = pooled_2.to(dtype=dtype)
            time_ids = compute_time_ids(latents.shape[0], args.resolution, device=device).to(dtype=dtype)

            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled_prompt_embeds, "time_ids": time_ids},
                return_dict=False,
            )[0]

            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            progress.update(1)
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

        if global_step >= args.max_train_steps:
            break

    progress.close()

    unet_lora_state_dict = get_peft_model_state_dict(unet)
    StableDiffusionXLPipeline.save_lora_weights(
        output_dir,
        unet_lora_layers=unet_lora_state_dict,
    )
    print(f"Saved LoRA weights to {output_dir}")


if __name__ == "__main__":
    main()
