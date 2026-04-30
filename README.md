# Auto Manga Panel Creator (SDXL + LoRA + ControlNet)

This project gives you a full-stack baseline for manga panel generation with character memory:

- **Backend**: FastAPI + Diffusers + SDXL + LoRA + ControlNet
- **Frontend**: Next.js UI for character creation and panel generation
- **Memory**: SQLite stores characters, image history, and LoRA paths

---

## 1) Setup Environment

### Prerequisites

- Python 3.10+ (3.10/3.11 recommended)
- Node.js 18+
- NVIDIA GPU with CUDA (recommended for SDXL)

### Create Python env

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### Install backend deps

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> If PyTorch GPU wheels are needed, install torch first from the official selector:
> [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

### Configure environment

```bash
copy .env.example .env
```

Edit `backend/.env` if needed (model IDs, offload options, CORS origin).

---

## 2) Install Frontend

```bash
cd ../frontend
npm install
```

Optional API URL override:

```bash
set NEXT_PUBLIC_API_BASE=http://localhost:8000
```

---

## 3) Build Base Generator (what is implemented)

The backend generator service is in `backend/app/services/generator_service.py`.

Implemented:

- Loads **SDXL** (`StableDiffusionXLPipeline`)
- Generates **4 outputs** by default
- Uses seed variation (`seed + index`) for controlled diversity
- Supports VRAM optimization:
  - fp16 on CUDA
  - CPU offload toggle
  - optional xformers

API already available:

- `POST /generate-with-character` (works even without a character; then it behaves as base generation)

---

## 4) Character System + Memory (what is implemented)

### Database schema

`backend/app/models.py` stores:

- `character_name`
- `image_paths`
- `lora_path`
- `embedding_vector` (reserved field, nullable)

### Character creation

Endpoint: `POST /create-character`

Flow:

1. Generate 4 images from character prompt
2. Save selected images to `backend/storage/characters/<name>/`
3. Store character row in SQLite
4. Auto-start LoRA training thread

### Auto LoRA training

- Job launcher: `backend/app/services/training_service.py`
- Trainer script: `backend/training/train_character_lora.py`
- Output LoRA path: `backend/storage/lora/characters/<character>/pytorch_lora_weights.safetensors`

### Character reuse

Endpoint: `POST /generate-with-character`

Flow:

1. Character detection by explicit `character_name` or prompt name match
2. Inject character token like `<tour>` into prompt
3. Load character LoRA (if training is completed)
4. Generate 4 panel variations

---

## 5) Reference Image + Text Generation (ControlNet)

Endpoint: `POST /generate-with-reference` (multipart form)

Inputs:

- `prompt` (required)
- `reference_image` (required file)
- `character_name` (optional)
- `control_mode` = `canny | openpose | depth`
- `strictness` (0.1-1.0)

Flow:

1. Preprocess reference image into control map (edge/pose/depth)
2. Load `StableDiffusionXLControlNetPipeline`
3. Apply character LoRA if character exists
4. Generate 4 conditioned variations

Strictness behavior:

- Higher strictness -> tighter structural match
- Lower strictness -> looser inspiration

---

## 6) Run Locally

### Start backend

```bash
cd backend
.venv\Scripts\activate
python main.py
```

Backend URL: `http://localhost:8000`

### Start frontend

```bash
cd frontend
npm run dev
```

Frontend URL: `http://localhost:3000`

---

## 7) API Quick Examples

### Create character

```bash
curl -X POST http://localhost:8000/create-character ^
  -H "Content-Type: application/json" ^
  -d "{\"character_name\":\"Tour\",\"prompt\":\"young swordsman, manga ink style, dynamic face\"}"
```

### Generate with character

```bash
curl -X POST http://localhost:8000/generate-with-character ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Tour is fighting an enemy in ruined city at sunset\",\"num_images\":4}"
```

### Generate with reference

```bash
curl -X POST http://localhost:8000/generate-with-reference ^
  -F "prompt=Tour is fighting an enemy, cinematic manga panel" ^
  -F "character_name=Tour" ^
  -F "control_mode=canny" ^
  -F "strictness=0.8" ^
  -F "reference_image=@C:/path/to/reference.png"
```

---

## 8) VRAM and Performance Notes

- Keep `num_images=4` but reduce `num_inference_steps` to 25-30 if VRAM is limited.
- Use `ENABLE_MODEL_CPU_OFFLOAD=true` to fit SDXL on smaller GPUs (slower but safer).
- For high VRAM cards, disable CPU offload for faster generation.
- Batch is currently prompt-list based (`[prompt] * num_images`) for efficient multi-output sampling.

---

## 9) Project Structure

```text
/backend
  /app
    /api
    /services
  /training
  /storage
  main.py
/frontend
  /components
  /pages
  /styles
```

---

## 10) Next improvements (recommended)

- Add async queue worker (RQ/Celery) for robust long LoRA jobs
- Add CLIP embedding storage in `embedding_vector` for semantic character retrieval
- Add ranking/feedback API to store selected "best" generations and retrain periodically
- Add user/project isolation for multi-user production usage
