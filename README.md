# 🕶️ Virtual Eyewear Try-On System

> Realistic eyewear try-on using **Stable Diffusion 2 Inpainting** + **ControlNet** + **Eyewear LoRA**  
> Optimised for **4 GB VRAM** · MediaPipe face alignment · Gradio UI

---

## System Architecture

```
Face Image ──┐
             ├─→ MediaPipe FaceMesh ──→ Geometric Alignment ──→ Mask Gen
Eyewear PNG ─┘        (478 landmarks)    (scale/rotate/translate)

                                         │
                                         ▼
                              SD2 Inpainting Pipeline
                              ├─ ControlNet (depth)
                              ├─ Eyewear LoRA  (n1x-ax/flux-glasses-vton)
                              └─ fp16 · attention slicing · CPU offload
                                         │
                                         ▼
                              512×512 Try-On Output
```

---

## Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU VRAM | 4 GB    | 6–8 GB      |
| RAM      | 16 GB   | 32 GB       |
| CUDA     | 11.8    | 12.x        |
| Disk     | 10 GB   | 20 GB       |

> **CPU mode** is supported (no GPU needed) but inference takes ~5–10 minutes per image.

---

## Quick Start

### 1. Quick Start (Windows)

Open PowerShell in the project directory and run:

```powershell
Set-ExecutionPolicy Bypass -Scope Process -Force
.\setup.ps1
```

This script will:
- Create a virtual environment (`venv`)
- Install PyTorch (with CUDA 11.8 support if GPU is detected)
- Download sample eyewear assets and face portraits
- Organize the project structure

### 2. Run the Gradio UI

```bash
# Activate the environment
.\venv\Scripts\activate

# Launch the UI
python app.py
```

### 2. Run the Gradio UI

```bash
# Full diffusion mode (first run downloads ~5 GB of models)
python app.py

# Geometric-only preview (instant, no GPU needed)
python app.py --no-diffusion

# Fewer diffusion steps (faster, slightly lower quality)
python app.py --steps 15

# Public shareable link
python app.py --share
```

Open **http://localhost:7860** in your browser.

### 3. CLI usage

```bash
python src/tryon_system.py \
    --face     my_photo.jpg \
    --eyewear  wayfarer.png \
    --output   result.png \
    --steps    20 \
    --seed     42

# Geometric-only (no diffusion, instant)
python src/tryon_system.py \
    --face     my_photo.jpg \
    --eyewear  wayfarer.png \
    --output   preview.png \
    --no-diffusion
```

---

## How It Works

### Step 1 — Face Landmark Extraction (MediaPipe)

- Detects **478 facial landmarks** using `mediapipe.FaceMesh`
- Extracts: pupil centres · eye corners · brow outline · nose bridge

### Step 2 — Geometric Alignment (Critical)

Before any diffusion, the eyewear is **precisely placed** using:

```
scale     = inter-pupil distance / eyewear lens span
rotation  = −arctan2(right_eye_y − left_eye_y, Δx)   # head tilt
position  = nose_bridge_top (landmark 168)
```

This prevents the diffusion model from hallucinating frame placement.

### Step 3 — Mask Generation

A soft elliptical mask covers the eye + nose-bridge region:
- Based on landmark positions (no SAM needed)
- Gaussian-blurred edges for smooth blending
- Dilated by 1.4× to include brow and side-frame areas

### Step 4 — Diffusion Inpainting

```python
pipe = StableDiffusionControlNetInpaintPipeline(
    base_model  = "stabilityai/stable-diffusion-2-inpainting",
    controlnet  = "lllyasviel/control_v11f1p_sd15_depth",
)
pipe.load_lora_weights("n1x-ax/flux-glasses-vton")
```

The **geometric composite** is used as `init_image` with `strength=0.75`,
so diffusion *refines* the overlay rather than generating from noise.

### Step 5 — VRAM Optimisations

```python
pipe.enable_sequential_cpu_offload()   # layers live on CPU, move to GPU one at a time
pipe.enable_attention_slicing(1)       # chunk attention computation
pipe.enable_xformers_memory_efficient_attention()
# torch_dtype=torch.float16 throughout
```

---

## Project Structure

```
eyewear-tryon/
├── app.py                      # Gradio UI (main entry point)
├── requirements.txt
├── assets/
│   └── eyewear/                # Catalogue PNG files (transparent bg)
│       ├── wayfarer.png
│       ├── aviator.png
│       └── round_gold.png
├── outputs/                    # Saved results
└── src/
    ├── face_processor.py       # MediaPipe + mask generation
    ├── eyewear_aligner.py      # Geometric alignment + compositing
    ├── diffusion_pipeline.py   # SD2 + ControlNet + LoRA
    └── tryon_system.py         # Main orchestrator
```

---

## Adding Eyewear to the Catalogue

Drop any **RGBA PNG** with a transparent background into `assets/eyewear/`.  
File name becomes the display label (underscores → spaces).

```bash
assets/eyewear/
├── slim_wire_frame.png      → "Slim Wire Frame"
├── oversized_round.png      → "Oversized Round"
└── cat_eye_tortoise.png     → "Cat Eye Tortoise"
```

Free sources:
- [OpenMoji](https://openmoji.org/) — SVG → PNG
- [Freepik](https://www.freepik.com/) — search "glasses PNG transparent"
- [ClipArtKey](https://www.clipartkey.com/)

---

## Performance Benchmarks

| Setup | Steps | Time (approx) |
|-------|-------|----------------|
| RTX 3060 (6 GB) + xformers | 25 | ~18 s |
| GTX 1660 Ti (4 GB) + xformers | 25 | ~35 s |
| GTX 1660 Ti (4 GB) no xformers | 25 | ~55 s |
| CPU only (no GPU) | 15 | ~8 min |

---

## Diffusion Prompt

```
photorealistic portrait of a person wearing {frame_type} glasses,
perfect fit on face, natural studio lighting, realistic lens reflections,
subtle frame shadows, high detail, 8k

Negative: blurry, cartoon, painting, deformed glasses, floating glasses,
          bad anatomy, distorted face, ugly, low quality, watermark
```

`frame_type` is auto-detected from eyewear aspect ratio:
`slim rectangular` · `rectangular` · `round` · `oversized square`

---

## Optional LoRA Training

Skip this initially — the pretrained LoRA works well.

If you want to fine-tune on your own glasses dataset:

```bash
pip install bitsandbytes datasets

accelerate launch train_lora.py \
  --model_name_or_path stabilityai/stable-diffusion-2-inpainting \
  --train_data_dir      ./glasses_dataset \
  --output_dir          ./lora_weights \
  --num_train_epochs    4 \
  --learning_rate       1e-4 \
  --rank                4 \
  --mixed_precision     fp16
```

Use the [STRAT-glasses](https://huggingface.co/datasets/strat-glasses) dataset.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| CUDA out of memory | Reduce `--steps` to 15; ensure xformers installed |
| No face detected | Use a clearer frontal face image; increase lighting |
| Glasses floating | Check that eyewear PNG has transparent (not white) background |
| Slow on CPU | Add `--no-diffusion` for instant geometric preview |
| LoRA load error | Check `peft` is installed: `pip install peft` |

---

## Credits

- **Base pipeline**: [GemFit](https://github.com/RauhanAhmed/GemFit) (adapted for eyewear)
- **Diffusion**: [HuggingFace Diffusers](https://github.com/huggingface/diffusers)
- **ControlNet**: [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)
- **Eyewear LoRA**: [n1x-ax/flux-glasses-vton](https://huggingface.co/n1x-ax/flux-glasses-vton)
- **Face Mesh**: [Google MediaPipe](https://mediapipe.dev/)
