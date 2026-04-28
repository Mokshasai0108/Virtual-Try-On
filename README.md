# 🕶️ Virtual Eyewear Try-On System

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)
![Gradio](https://img.shields.io/badge/UI-Gradio-ff69b4.svg)
![Stable Diffusion](https://img.shields.io/badge/AI-Stable%20Diffusion%202-blueviolet.svg)

> Realistic eyewear try-on using **Stable Diffusion 2 Inpainting**, **ControlNet (Depth)**, and **Eyewear LoRA**.
> Optimised for **4 GB VRAM** with MediaPipe face alignment and a Gradio web interface.

---

## 📸 Key Features

- **High-Fidelity Inpainting**: Uses Stable Diffusion 2 Inpainting fused with a custom Eyewear LoRA to generate realistic lighting, shadows, and reflections.
- **Precision Alignment**: Leverages MediaPipe FaceMesh (478 landmarks) for exact geometric placement of frames before diffusion, preventing hallucinations.
- **Low VRAM Optimised**: Runs on as little as 4 GB VRAM using attention slicing, `xformers`, and sequential CPU offloading.
- **CPU Fallback**: Can run completely without a GPU (though slower) or in a zero-diffusion "geometric only" mode for instant previews.
- **Web UI & CLI**: Easy-to-use Gradio web interface alongside a powerful Command Line Interface for batch processing.

---

## 🏗 System Architecture

```text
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

## 💻 Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU VRAM | 4 GB    | 6–8 GB      |
| RAM      | 16 GB   | 32 GB       |
| CUDA     | 11.8    | 12.x        |
| Disk     | 10 GB   | 20 GB       |

> **CPU mode** is supported (no GPU needed) but inference takes ~5–10 minutes per image.

---

## 🚀 Quick Start

### 1. Installation

**Windows:**
Open PowerShell in the project directory and run the automated setup script:

```powershell
Set-ExecutionPolicy Bypass -Scope Process -Force
.\setup.ps1
```

**Linux / macOS:**
Run the shell script:

```bash
bash setup.sh
```

These scripts will automatically:
- Create a virtual environment (`venv`)
- Install PyTorch (with CUDA support if a GPU is detected)
- Download sample eyewear assets and face portraits
- Organize the project structure

### 2. Launch the Web UI

**Windows (Shortcut):**
Simply double-click `run.bat` to activate the environment and start the app.

**Manual Launch (All Platforms):**
```bash
# Activate the environment
# Windows: .\venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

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

### 3. Command Line Interface (CLI)

You can bypass the UI and generate images directly from the terminal:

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

## 🧠 How It Works

### Step 1 — Face Landmark Extraction (MediaPipe)
- Detects **478 facial landmarks** using `mediapipe.FaceMesh`.
- Extracts precise coordinates for the pupil centres, eye corners, brow outline, and nose bridge.

### Step 2 — Geometric Alignment (Critical)
Before any diffusion occurs, the eyewear is **precisely placed** on the face using trigonometry:
```text
scale     = inter-pupil distance / eyewear lens span
rotation  = −arctan2(right_eye_y − left_eye_y, Δx)   # accounts for head tilt
position  = nose_bridge_top (landmark 168)
```
This physical anchoring prevents the diffusion model from guessing where the glasses should go.

### Step 3 — Mask Generation
A soft elliptical mask covers the eye and nose-bridge region:
- Based on physical landmark positions (no segment-anything-model needed).
- Gaussian-blurred edges for smooth blending.
- Dilated by 1.4× to include brow and side-frame areas.

### Step 4 — Diffusion Inpainting
```python
pipe = StableDiffusionControlNetInpaintPipeline(
    base_model  = "stabilityai/stable-diffusion-2-inpainting",
    controlnet  = "lllyasviel/control_v11f1p_sd15_depth",
)
pipe.load_lora_weights("n1x-ax/flux-glasses-vton")
```
The **geometric composite** is used as the `init_image` with `strength=0.75`, meaning diffusion *refines* the overlay (adding shadows and reflections) rather than generating eyewear from scratch.

### Step 5 — VRAM Optimisations
To fit within 4 GB of VRAM, the pipeline applies several aggressive memory-saving techniques:
```python
pipe.enable_sequential_cpu_offload()   # loads layers to GPU one at a time
pipe.enable_attention_slicing(1)       # chunks attention computation
pipe.enable_xformers_memory_efficient_attention()
# torch_dtype=torch.float16 throughout
```

---

## 📁 Project Structure

```text
eyewear-tryon/
├── app.py                      # Gradio UI (main entry point)
├── requirements.txt
├── setup.ps1 / setup.sh        # Environment setup scripts
├── run.bat                     # Windows quick-launcher
├── assets/
│   └── eyewear/                # Catalogue PNG files (transparent bg)
│       ├── wayfarer.png
│       └── aviator.png
├── outputs/                    # Saved results
└── src/
    ├── face_processor.py       # MediaPipe + mask generation
    ├── eyewear_aligner.py      # Geometric alignment + compositing
    ├── diffusion_pipeline.py   # SD2 + ControlNet + LoRA
    └── tryon_system.py         # Main orchestrator
```

---

## 👓 Adding Eyewear to the Catalogue

Drop any **RGBA PNG** with a transparent background into the `assets/eyewear/` folder.
The file name automatically becomes the display label in the UI (underscores are converted to spaces).

```text
assets/eyewear/
├── slim_wire_frame.png      → "Slim Wire Frame"
├── oversized_round.png      → "Oversized Round"
└── cat_eye_tortoise.png     → "Cat Eye Tortoise"
```

> **Note on Backgrounds**: Glasses must have a transparent background to work correctly. If your glasses have a solid white background, run the included `fix_transparency.py` script to automatically convert it to transparency!

**Free sources for frames:**
- [OpenMoji](https://openmoji.org/) — SVG → PNG
- [Freepik](https://www.freepik.com/) — Search "glasses PNG transparent"
- [ClipArtKey](https://www.clipartkey.com/)

---

## ⏱ Performance Benchmarks

| Hardware Setup                  | Steps | Approx. Time |
|---------------------------------|-------|--------------|
| RTX 3060 (6 GB) + xformers      | 25    | ~18 s        |
| GTX 1660 Ti (4 GB) + xformers   | 25    | ~35 s        |
| GTX 1660 Ti (4 GB) no xformers  | 25    | ~55 s        |
| CPU only (no GPU)               | 15    | ~8 min       |
