"""
Diffusion Try-On Pipeline  —  v3  (PROPER try-on, not overlay)

THE CORE PROBLEM WITH v1/v2:
  - strength=0.75 on the composited overlay = diffusion just cleaned up
    a sticker. The model never truly "grew" the glasses onto the face.
  - The init_image was the geometric overlay (glasses pasted on face).
    SD saw "glasses already there" and just refined edges — no skin
    interaction, no nose-pad shadows, no lens depth.

THE RIGHT APPROACH:
  1. init_image = ORIGINAL CLEAN FACE (no glasses at all)
  2. mask = eye region (what we want to inpaint)
  3. conditioning_image = the aligned eyewear PNG fed to IP-Adapter
     OR used as ControlNet reference so the model knows WHAT glasses to draw
  4. strength = 0.92-0.99  →  model re-generates the eye region from scratch
     guided only by: (a) the face context outside the mask, (b) the prompt,
     (c) the eyewear reference image

  This way SD2 inpainting draws the glasses AS PART OF THE FACE —
  with proper occlusion, skin shadows under nose pads, reflections, depth.

ARCHITECTURE CHANGE:
  OLD:  face+sticker → SD (strength 0.75) → slightly better sticker
  NEW:  clean face   → SD (strength 0.95) with eyewear ref → real try-on

  We use IP-Adapter (image prompt) to inject the eyewear style/shape,
  and ControlNet-Canny on the eyewear PNG to preserve frame structure.

MODEL CHOICES (all work on 4 GB VRAM with optimisations):
  - runwayml/stable-diffusion-inpainting   (SD 1.5, better LoRA compat)
  - stabilityai/stable-diffusion-2-inpainting
  We default to SD1.5 inpainting because:
    * IP-Adapter is only available for SD1.5
    * More LoRAs available
    * Slightly lower VRAM footprint

PIPELINE A — with IP-Adapter (best quality, recommended):
  StableDiffusionInpaintPipeline + ip_adapter_image=eyewear_img
  The IP-Adapter encodes the eyewear appearance and injects it into
  cross-attention, so the model knows exactly what glasses to draw.

PIPELINE B — ControlNet-Canny fallback (if IP-Adapter unavailable):
  StableDiffusionControlNetInpaintPipeline
  Canny edges of the aligned eyewear give the model frame structure.

PIPELINE C — prompt-only fallback (CPU / minimal VRAM):
  Plain StableDiffusionInpaintPipeline with detailed text prompt.
  Least faithful to specific frame design but still better than overlay.
"""

import gc
import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageEnhance

logger = logging.getLogger(__name__)

# ── Optional imports ─────────────────────────────────────────────────────────
try:
    from diffusers import (
        StableDiffusionInpaintPipeline,
        ControlNetModel,
        StableDiffusionControlNetInpaintPipeline,
        DDIMScheduler,
        EulerDiscreteScheduler,
    )
    DIFFUSERS_OK = True
except ImportError:
    DIFFUSERS_OK = False
    logger.warning("diffusers not installed")

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_OK = True
except ImportError:
    TRANSFORMERS_OK = False

# ── Model IDs ────────────────────────────────────────────────────────────────
# SD1.5 inpainting — required for IP-Adapter
SD15_INPAINT      = "runwayml/stable-diffusion-inpainting"
# ControlNet canny for SD1.5
CN_CANNY_15       = "lllyasviel/sd-controlnet-canny"
# IP-Adapter weights (loaded via load_ip_adapter)
IP_ADAPTER_REPO   = "h94/IP-Adapter"
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"   # ~50 MB

OUTPUT_SIZE = (512, 512)

# ── Prompts ───────────────────────────────────────────────────────────────────
# Highly specific — gives SD a clear signal of what to generate
PROMPT = (
    "RAW photo, a person wearing {frame_type} eyeglasses, "
    "frames resting naturally on nose bridge, nose pads visible, "
    "temple arms extending to ears, correct perspective, "
    "subsurface skin scattering, soft shadow under nose pads, "
    "photorealistic, sharp focus, natural indoor lighting, "
    "DSLR, 85mm portrait lens, f/2.8"
)
NEGATIVE = (
    "floating glasses, detached glasses, glasses not touching face, "
    "sticker, overlay, pasted, bad proportions, crooked, tilted wrong, "
    "cartoon, illustration, painting, 3d render, anime, "
    "low quality, blurry, watermark, deformed, bad anatomy, "
    "extra limbs, missing nose pads, missing temples"
)

# ─────────────────────────────────────────────────────────────────────────────
# Utility: extract canny edge map from eyewear PNG
# ─────────────────────────────────────────────────────────────────────────────

def _eyewear_to_canny(eyewear: Image.Image, target_size=(512,512)) -> Image.Image:
    """
    Convert eyewear PNG → canny edge map for ControlNet.
    We composite on white first so frame edges are clean.
    """
    import cv2
    # Composite onto white background
    bg = Image.new("RGBA", eyewear.size, (255, 255, 255, 255))
    bg.paste(eyewear, mask=eyewear.split()[3] if eyewear.mode == "RGBA" else None)
    gray = np.array(bg.convert("L").resize(target_size, Image.LANCZOS))
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    # Dilate slightly so thin frames survive
    kernel = np.ones((2,2), np.uint8)
    edges  = cv2.dilate(edges, kernel, iterations=1)
    edge_rgb = Image.fromarray(edges).convert("RGB")
    return edge_rgb


def _prepare_mask(mask: Image.Image, dilate_px: int = 8) -> Image.Image:
    """
    Prepare inpainting mask:
    - Resize to 512×512
    - Hard-binarise at 30 threshold (keep soft original edges)
    - Dilate slightly so SD has room to generate frame edges naturally
    """
    import cv2
    m = np.array(mask.resize(OUTPUT_SIZE, Image.LANCZOS).convert("L"))
    # Soft threshold — keep partial-alpha regions
    m = np.clip(m.astype(np.float32) * 1.5, 0, 255).astype(np.uint8)
    # Small dilation so the model can paint frame edges
    k = np.ones((dilate_px, dilate_px), np.uint8)
    m = cv2.dilate(m, k, iterations=1)
    return Image.fromarray(m)

# ─────────────────────────────────────────────────────────────────────────────
# Depth estimator (for ControlNet depth fallback)
# ─────────────────────────────────────────────────────────────────────────────
_depth_pipe = None

def _get_depth_pipe():
    global _depth_pipe
    if _depth_pipe is None and TRANSFORMERS_OK:
        try:
            _depth_pipe = hf_pipeline(
                "depth-estimation", model="Intel/dpt-hybrid-midas",
                device=0 if torch.cuda.is_available() else -1,
            )
        except Exception as e:
            logger.warning(f"Depth estimator load failed: {e}")
    return _depth_pipe

def estimate_depth(image: Image.Image) -> Image.Image:
    p = _get_depth_pipe()
    if p is None:
        return Image.new("RGB", image.size, (128, 128, 128))
    depth = p(image)["depth"]
    return Image.merge("RGB", [depth]*3).resize(image.size, Image.LANCZOS)

# ─────────────────────────────────────────────────────────────────────────────
# VRAM helpers
# ─────────────────────────────────────────────────────────────────────────────

# def _optimise(pipe):
#     pipe.enable_sequential_cpu_offload()
#     pipe.enable_attention_slicing(1)
#     try:
#         pipe.enable_xformers_memory_efficient_attention()
#         logger.info("xformers enabled")
#     except Exception:
#         pass
#     return pipe

def _optimise(pipe):
    # For newer PyTorch (2.0+), SDPA is used by default and is very efficient.
    # We use sequential_cpu_offload for 4GB VRAM support.
    pipe.enable_sequential_cpu_offload()
    # pipe.enable_attention_slicing(1) # SDPA usually doesn't need this
    logger.info("Using SDPA (torch.nn.functional.scaled_dot_product_attention) for optimization")
    return pipe

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline builders
# ─────────────────────────────────────────────────────────────────────────────

def _build_ip_adapter_pipeline(dtype, device):
    """
    Pipeline A: SD1.5 inpainting + IP-Adapter image conditioning.
    IP-Adapter encodes the eyewear image into cross-attention → model
    draws glasses matching the exact frame shape/colour.
    """
    logger.info("Building Pipeline A: SD1.5 inpainting + IP-Adapter …")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        SD15_INPAINT, torch_dtype=dtype, safety_checker=None,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    # Load IP-Adapter
    pipe.load_ip_adapter(IP_ADAPTER_REPO, subfolder="models",
                         weight_name=IP_ADAPTER_WEIGHT)
    pipe.set_ip_adapter_scale(0.6)   # 0.6 = strong shape guidance, identity retained
    _optimise(pipe)
    return pipe, "ip_adapter"


def _build_controlnet_pipeline(dtype, device):
    """
    Pipeline B: SD1.5 inpainting + ControlNet-Canny on eyewear edges.
    Fallback when IP-Adapter fails (e.g. weights unavailable).
    """
    logger.info("Building Pipeline B: SD1.5 inpainting + ControlNet-Canny …")
    controlnet = ControlNetModel.from_pretrained(CN_CANNY_15, torch_dtype=dtype)
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        SD15_INPAINT, controlnet=controlnet, torch_dtype=dtype, safety_checker=None,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    _optimise(pipe)
    return pipe, "controlnet_canny"


def _build_plain_pipeline(dtype, device):
    """
    Pipeline C: Plain SD1.5 inpainting with text prompt only.
    Lowest quality but most compatible / lowest VRAM.
    """
    logger.info("Building Pipeline C: plain SD1.5 inpainting (text-only) …")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        SD15_INPAINT, torch_dtype=dtype, safety_checker=None,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    _optimise(pipe)
    return pipe, "plain"


def build_pipeline(device="auto"):
    if not DIFFUSERS_OK:
        return None, None
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Try best pipeline first, fall back gracefully
    for builder in [_build_ip_adapter_pipeline,
                    _build_controlnet_pipeline,
                    _build_plain_pipeline]:
        try:
            pipe, mode = builder(dtype, device)
            logger.info(f"Pipeline ready: {mode}")
            return pipe, mode
        except Exception as e:
            logger.warning(f"{builder.__name__} failed: {e}")

    logger.error("All pipeline builds failed")
    return None, None

# ─────────────────────────────────────────────────────────────────────────────
# Post-processing: blend only the inpainted region back onto original face
# This is THE KEY step that makes it look like a real try-on instead of
# a complete face replacement — we keep the person's skin/background exactly.
# ─────────────────────────────────────────────────────────────────────────────

def _composite_result(
    original_face: Image.Image,
    inpainted:     Image.Image,
    mask:          Image.Image,
    feather_px:    int = 20,
) -> Image.Image:
    """
    Blend the inpainted eye region back onto the original face.

    - OUTSIDE the mask: 100% original (skin, hair, background untouched)
    - INSIDE  the mask: inpainted result (glasses drawn by SD)
    - EDGE of mask:     smooth Gaussian feather for seamless join

    This preserves identity perfectly and avoids the "whole face changed"
    problem that happens when you use the inpainted image directly.
    """
    orig = original_face.convert("RGB").resize(OUTPUT_SIZE, Image.LANCZOS)
    inp  = inpainted.convert("RGB").resize(OUTPUT_SIZE, Image.LANCZOS)

    # Smooth the mask edges
    m = mask.resize(OUTPUT_SIZE, Image.LANCZOS).convert("L")
    m = m.filter(ImageFilter.GaussianBlur(feather_px))
    # Ensure full opacity in the centre (glasses region)
    m_arr = np.array(m, dtype=np.float32) / 255.0
    # Remap: bring the mid-range up so blend is decisive in centre
    m_arr = np.clip(m_arr * 1.4, 0, 1)
    m_soft = Image.fromarray((m_arr * 255).astype(np.uint8))

    # Composite: orig * (1-m) + inpainted * m
    orig_arr = np.array(orig,  dtype=np.float32)
    inp_arr  = np.array(inp,   dtype=np.float32)
    alpha    = m_arr[:, :, np.newaxis]
    blended  = orig_arr * (1 - alpha) + inp_arr * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class DiffusionTryOn:
    def __init__(
        self,
        num_steps:      int   = 30,
        guidance_scale: float = 7.5,
        seed:           int   = 42,
        inpaint_strength: float = 0.98,  # HIGH strength = model redraws, not overlays
    ):
        self.num_steps        = num_steps
        self.guidance_scale   = guidance_scale
        self.seed             = seed
        self.inpaint_strength = inpaint_strength
        self._pipe            = None
        self._mode            = None

    def _ensure_pipe(self):
        if self._pipe is None:
            self._pipe, self._mode = build_pipeline()
        return self._pipe

    def generate(
        self,
        face_image:    Image.Image,   # CLEAN original face (no glasses)
        mask_image:    Image.Image,   # eye region mask
        eyewear_image: Image.Image,   # eyewear PNG (used as IP-Adapter ref)
        frame_type:    str = "rectangular",
    ) -> Image.Image:
        """
        Generate a realistic try-on by inpainting the eye region from scratch.

        KEY DIFFERENCE from v1:
          - face_image is the ORIGINAL clean face, NOT the geometric overlay
          - inpaint_strength is 0.95-0.99 (model generates, not refines)
          - eyewear_image is used as IP-Adapter conditioning (if available)
          - result is blended back onto original face preserving identity
        """
        pipe = self._ensure_pipe()
        if pipe is None:
            logger.warning("No diffusion pipeline — returning clean face")
            return face_image.convert("RGB").resize(OUTPUT_SIZE, Image.LANCZOS)

        # Prepare inputs
        face_512 = face_image.convert("RGB").resize(OUTPUT_SIZE, Image.LANCZOS)
        mask_512 = _prepare_mask(mask_image, dilate_px=10)
        eyewear_ref = eyewear_image.convert("RGBA").resize((224, 224), Image.LANCZOS)
        # White-background version for IP-Adapter (cleaner encoding)
        ew_bg = Image.new("RGB", (224, 224), (255, 255, 255))
        if eyewear_ref.mode == "RGBA":
            ew_bg.paste(eyewear_ref, mask=eyewear_ref.split()[3])
        else:
            ew_bg.paste(eyewear_ref)

        prompt   = PROMPT.format(frame_type=frame_type)
        gen      = torch.Generator(
            device="cuda" if torch.cuda.is_available() else "cpu"
        ).manual_seed(self.seed)

        kwargs = dict(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            image=face_512,           # CLEAN FACE — not the overlay
            mask_image=mask_512,
            num_inference_steps=self.num_steps,
            guidance_scale=self.guidance_scale,
            generator=gen,
            height=512, width=512,
            strength=self.inpaint_strength,  # 0.95-0.99 = redraw region
        )

        # Mode-specific conditioning
        if self._mode == "ip_adapter":
            kwargs["ip_adapter_image"] = [ew_bg]   # Must be a list for multi-adapter support

        elif self._mode == "controlnet_canny":
            canny = _eyewear_to_canny(eyewear_image, target_size=OUTPUT_SIZE)
            kwargs["control_image"] = canny
            kwargs["controlnet_conditioning_scale"] = 0.7

        elif self._mode == "plain":
            # Add more explicit frame description to the prompt
            kwargs["prompt"] = (
                f"RAW photo, a real person wearing thick black {frame_type} "
                "eyeglasses with nose pads sitting on nose, photorealistic, "
                "sharp, natural light, 85mm"
            )
            kwargs["guidance_scale"] = 9.0   # higher CFG for text-only mode

        logger.info(
            f"Inpainting: mode={self._mode}  steps={self.num_steps}"
            f"  strength={self.inpaint_strength}  frame={frame_type}"
        )

        with torch.inference_mode():
            result = pipe(**kwargs)

        inpainted = result.images[0]

        # CRITICAL: blend result back onto original face
        # This keeps the person's skin/background identical and only
        # replaces the eye region with the AI-generated glasses
        final = _composite_result(face_image, inpainted, mask_image, feather_px=18)

        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()
        return final
